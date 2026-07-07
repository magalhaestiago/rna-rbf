from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


DATASET_DIR = Path(__file__).resolve().parent / "DryBeanDataset"
XLSX_PATH = DATASET_DIR / "Dry_Bean_Dataset.xlsx"
CSV_PATH = DATASET_DIR / "Dry_Bean_Dataset.csv"
ARFF_PATH = DATASET_DIR / "Dry_Bean_Dataset.arff"
REPORT_PATH = Path(__file__).resolve().parent / "rbf_report.md"
RESULTS_PATH = Path(__file__).resolve().parent / "rbf_results.json"

LEARNING_RATE = 0.01
PRECISION = 1e-7
TEST_SAMPLE_COUNT = 374
RANDOM_SEED = 42
MAX_KMEANS_ITERATIONS = 300
MAX_EPOCHS = 100_000
PROGRESS_INTERVAL = 2_000
TARGET_COLUMN = "Class"
PREPROCESSING_LOWER_QUANTILE = 0.01
PREPROCESSING_UPPER_QUANTILE = 0.99


@dataclass
class DatasetBundle:
    dataframe: pd.DataFrame
    source: str


@dataclass
class FeaturePreprocessor:
    lower_bounds: np.ndarray
    upper_bounds: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    @property
    def description(self) -> str:
        lower_pct = int(PREPROCESSING_LOWER_QUANTILE * 100)
        upper_pct = int(PREPROCESSING_UPPER_QUANTILE * 100)
        return f"quantile clipping ({lower_pct}%-{upper_pct}%) + z-score"


def parse_arff(arff_path: Path) -> pd.DataFrame:
    attribute_names: list[str] = []
    data_rows: list[list[str]] = []
    in_data_section = False

    with arff_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue
            lower_line = line.lower()
            if lower_line.startswith("@attribute"):
                parts = line.split()
                attribute_names.append(parts[1])
                continue
            if lower_line.startswith("@data"):
                in_data_section = True
                continue
            if in_data_section:
                data_rows.append([value.strip() for value in line.split(",")])

    dataframe = pd.DataFrame(data_rows, columns=attribute_names)
    numeric_columns = [column for column in dataframe.columns if column != TARGET_COLUMN]
    dataframe[numeric_columns] = dataframe[numeric_columns].apply(pd.to_numeric)
    dataframe[TARGET_COLUMN] = dataframe[TARGET_COLUMN].astype(str).str.strip().str.upper()
    return dataframe


def load_dataset() -> DatasetBundle:
    if XLSX_PATH.exists():
        try:
            dataframe = pd.read_excel(XLSX_PATH, engine="openpyxl")
            dataframe[TARGET_COLUMN] = dataframe[TARGET_COLUMN].astype(str).str.strip().str.upper()
            dataframe.to_csv(CSV_PATH, index=False)
            return DatasetBundle(dataframe=dataframe, source="xlsx")
        except Exception as exc:
            print(f"Falha ao converter XLSX para CSV ({exc}). Usando ARFF como fallback.")

    if ARFF_PATH.exists():
        dataframe = parse_arff(ARFF_PATH)
        dataframe.to_csv(CSV_PATH, index=False)
        return DatasetBundle(dataframe=dataframe, source="arff")

    if CSV_PATH.exists():
        dataframe = pd.read_csv(CSV_PATH)
        dataframe[TARGET_COLUMN] = dataframe[TARGET_COLUMN].astype(str).str.strip().str.upper()
        return DatasetBundle(dataframe=dataframe, source="csv")

    raise FileNotFoundError("Nenhuma fonte de dados do Dry Bean foi encontrada.")


def stratified_split(
    dataframe: pd.DataFrame,
    target_column: str,
    test_sample_count: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if test_sample_count <= 0:
        raise ValueError("O conjunto de teste deve ter pelo menos uma amostra.")
    if test_sample_count >= len(dataframe):
        raise ValueError("O conjunto de teste deve ser menor que o total de amostras.")

    rng = np.random.default_rng(seed)
    grouped_indices: list[np.ndarray] = []
    for _, group in dataframe.groupby(target_column, sort=False):
        indices = group.index.to_numpy(copy=True)
        rng.shuffle(indices)
        grouped_indices.append(indices)

    n_classes = len(grouped_indices)
    if test_sample_count < n_classes:
        raise ValueError("O conjunto de teste deve ter ao menos uma amostra por classe.")

    class_sizes = np.array([len(indices) for indices in grouped_indices], dtype=int)
    max_test_per_class = class_sizes - 1
    test_allocations = np.ones(n_classes, dtype=int)
    remaining = test_sample_count - n_classes

    if remaining > 0:
        class_proportions = class_sizes / class_sizes.sum()
        raw_additional_allocations = class_proportions * remaining
        additional_allocations = np.floor(raw_additional_allocations).astype(int)
        additional_allocations = np.minimum(additional_allocations, max_test_per_class - test_allocations)
        test_allocations += additional_allocations

        remaining -= int(additional_allocations.sum())
        remainders = raw_additional_allocations - np.floor(raw_additional_allocations)
        for class_index in np.argsort(-remainders):
            if remaining == 0:
                break
            if test_allocations[class_index] >= max_test_per_class[class_index]:
                continue
            test_allocations[class_index] += 1
            remaining -= 1

        if remaining > 0:
            available_capacity = max_test_per_class - test_allocations
            for class_index in np.argsort(-available_capacity):
                if remaining == 0:
                    break
                capacity = available_capacity[class_index]
                if capacity <= 0:
                    continue
                increment = min(capacity, remaining)
                test_allocations[class_index] += increment
                remaining -= increment

        if remaining > 0:
            raise ValueError("Nao foi possivel montar um conjunto de teste estratificado com o tamanho solicitado.")

    train_indices: list[int] = []
    test_indices: list[int] = []

    for indices, test_size in zip(grouped_indices, test_allocations, strict=True):
        test_indices.extend(indices[:test_size].tolist())
        train_indices.extend(indices[test_size:].tolist())

    train_frame = dataframe.loc[train_indices].reset_index(drop=True)
    test_frame = dataframe.loc[test_indices].reset_index(drop=True)
    return train_frame, test_frame


def fit_feature_preprocessor(samples: np.ndarray) -> FeaturePreprocessor:
    lower_bounds = np.quantile(samples, PREPROCESSING_LOWER_QUANTILE, axis=0)
    upper_bounds = np.quantile(samples, PREPROCESSING_UPPER_QUANTILE, axis=0)
    clipped_samples = np.clip(samples, lower_bounds, upper_bounds)

    mean = clipped_samples.mean(axis=0)
    std = clipped_samples.std(axis=0)
    std[std == 0.0] = 1.0

    return FeaturePreprocessor(
        lower_bounds=lower_bounds,
        upper_bounds=upper_bounds,
        mean=mean,
        std=std,
    )


def transform_features(samples: np.ndarray, preprocessor: FeaturePreprocessor) -> np.ndarray:
    clipped_samples = np.clip(samples, preprocessor.lower_bounds, preprocessor.upper_bounds)
    return (clipped_samples - preprocessor.mean) / preprocessor.std


def kmeans_plus_plus_initialization(
    samples: np.ndarray,
    n_clusters: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n_samples, n_features = samples.shape
    centers = np.empty((n_clusters, n_features), dtype=float)

    first_index = int(rng.integers(n_samples))
    centers[0] = samples[first_index]
    closest_distance_sq = np.sum((samples - centers[0]) ** 2, axis=1)

    for cluster_index in range(1, n_clusters):
        total_distance = float(closest_distance_sq.sum())
        if total_distance <= 0.0:
            next_index = int(rng.integers(n_samples))
        else:
            probabilities = closest_distance_sq / total_distance
            cumulative = np.cumsum(probabilities)
            random_value = rng.random()
            next_index = int(np.searchsorted(cumulative, random_value, side="right"))
            next_index = min(next_index, n_samples - 1)
        centers[cluster_index] = samples[next_index]
        distance_sq = np.sum((samples - centers[cluster_index]) ** 2, axis=1)
        closest_distance_sq = np.minimum(closest_distance_sq, distance_sq)

    return centers


def kmeans(samples: np.ndarray, n_clusters: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    centers = kmeans_plus_plus_initialization(samples, n_clusters, rng)

    for _ in range(MAX_KMEANS_ITERATIONS):
        distance_sq = np.sum((samples[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(distance_sq, axis=1)

        new_centers = centers.copy()
        for cluster_index in range(n_clusters):
            members = samples[labels == cluster_index]
            if len(members) == 0:
                farthest_index = int(np.argmax(np.min(distance_sq, axis=1)))
                new_centers[cluster_index] = samples[farthest_index]
            else:
                new_centers[cluster_index] = members.mean(axis=0)

        shift = float(np.linalg.norm(new_centers - centers))
        centers = new_centers
        if shift < 1e-6:
            break

    distance_sq = np.sum((samples[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    labels = np.argmin(distance_sq, axis=1)
    return centers, labels


def compute_cluster_variances(
    samples: np.ndarray,
    centers: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    global_variance = float(np.mean(np.var(samples, axis=0)))
    safe_global_variance = max(global_variance, 1e-6)
    variances = np.empty(centers.shape[0], dtype=float)

    for cluster_index in range(centers.shape[0]):
        members = samples[labels == cluster_index]
        if len(members) == 0:
            variances[cluster_index] = safe_global_variance
            continue
        squared_norms = np.sum((members - centers[cluster_index]) ** 2, axis=1)
        variance = float(np.mean(squared_norms))
        variances[cluster_index] = max(variance, 1e-6)

    return variances


def compute_rbf_activations(
    samples: np.ndarray,
    centers: np.ndarray,
    variances: np.ndarray,
) -> np.ndarray:
    distance_sq = np.sum((samples[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    safe_variances = np.maximum(variances, 1e-6)
    return np.exp(-distance_sq / (2.0 * safe_variances[None, :]))


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped_values = np.clip(values, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-clipped_values))


def postprocess_outputs(outputs: np.ndarray) -> np.ndarray:
    processed = np.zeros_like(outputs, dtype=int)
    winner_indices = np.argmax(outputs, axis=1)
    processed[np.arange(outputs.shape[0]), winner_indices] = 1
    return processed


def train_output_layer(
    activations: np.ndarray,
    targets: np.ndarray,
    learning_rate: float,
    precision: float,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    n_hidden = activations.shape[1]
    n_outputs = targets.shape[1]
    weights = np.zeros((n_hidden, n_outputs), dtype=float)
    bias = np.zeros(n_outputs, dtype=float)
    previous_loss: float | None = None

    for epoch in range(1, MAX_EPOCHS + 1):
        linear_response = activations @ weights + bias
        outputs = sigmoid(linear_response)
        error = targets - outputs
        loss = 0.5 * float(np.mean(np.square(error)))

        if previous_loss is not None and abs(previous_loss - loss) < precision:
            return weights, bias, epoch, loss

        if epoch % PROGRESS_INTERVAL == 0:
            print(f"Epoca {epoch}: MSE={loss:.12f}")

        delta = error * outputs * (1.0 - outputs)
        weight_update = learning_rate * (activations.T @ delta) / activations.shape[0]
        bias_update = learning_rate * delta.mean(axis=0)

        weights += weight_update
        bias += bias_update

        previous_loss = loss

    return weights, bias, MAX_EPOCHS, loss


def build_markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    data_lines = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, separator_line, *data_lines])


def save_report(results: dict[str, object]) -> None:
    cluster_headers = ["Cluster", "Tamanho", "Variancia"] + results["feature_names"]
    cluster_rows: list[list[str]] = []
    for cluster in results["clusters"]:
        row = [
            str(cluster["cluster_id"]),
            str(cluster["size"]),
            f"{cluster['variance']:.10f}",
        ]
        row.extend(f"{cluster['center_original_scale'][feature]:.6f}" for feature in results["feature_names"])
        cluster_rows.append(row)

    weight_headers = ["Centro RBF"] + results["class_labels"]
    weight_rows: list[list[str]] = []
    for index, weight_vector in enumerate(results["output_layer"]["weights"], start=1):
        weight_rows.append([f"phi_{index}", *[f"{weight:.10f}" for weight in weight_vector]])

    bias_headers = ["Classe", "Bias", "Limiar (theta = -bias)"]
    bias_rows = [
        [label, f"{bias_value:.10f}", f"{threshold_value:.10f}"]
        for label, bias_value, threshold_value in zip(
            results["class_labels"],
            results["output_layer"]["bias"],
            results["output_layer"]["threshold"],
            strict=True,
        )
    ]

    confusion_headers = ["Desejado\\Predito", *results["class_labels"]]
    confusion_rows: list[list[str]] = []
    confusion_matrix = results["test"]["confusion_matrix"]
    for class_label, values in zip(results["class_labels"], confusion_matrix, strict=True):
        confusion_rows.append([class_label, *[str(value) for value in values]])

    report_sections = [
        "# Experimento RBF - Dry Bean Dataset",
        "",
        "## Configuracao",
        f"- Fonte de dados utilizada: `{results['data_source']}`",
        f"- CSV gerado em: `{CSV_PATH}`",
        f"- Taxa de aprendizado: `{results['learning_rate']}`",
        f"- Precisao de convergencia: `{results['precision']}`",
        f"- Pre-processamento: `{results['preprocessing']['description']}`",
        f"- Instancias de teste solicitadas: `{results['requested_test_samples']}`",
        f"- Instancias de teste obtidas: `{results['test_samples']}`",
        f"- Semente aleatoria: `{results['random_seed']}`",
        f"- Numero de centros RBF: `{results['n_clusters']}`",
        "",
        "## Centros dos agrupamentos e variancias",
        build_markdown_table(cluster_headers, cluster_rows),
        "",
        "## Camada de saida apos a convergencia",
        f"- Epocas ate o criterio de parada: `{results['output_layer']['epochs']}`",
        f"- MSE final: `{results['output_layer']['final_mse']:.12f}`",
        "",
        "### Pesos",
        build_markdown_table(weight_headers, weight_rows),
        "",
        "### Limiares",
        build_markdown_table(bias_headers, bias_rows),
        "",
        "## Teste",
        f"- Taxa de acertos apos o pos-processamento: `{results['test']['accuracy']:.6%}`",
        f"- Acertos: `{results['test']['correct_predictions']}/{results['test']['total_samples']}`",
        f"- Pos-processamento: `{results['test']['postprocessing']}`",
        "",
        "### Matriz de confusao",
        build_markdown_table(confusion_headers, confusion_rows),
        "",
    ]
    REPORT_PATH.write_text("\n".join(report_sections), encoding="utf-8")


def main() -> None:
    dataset = load_dataset()
    dataframe = dataset.dataframe.copy()
    feature_names = [column for column in dataframe.columns if column != TARGET_COLUMN]
    dataframe[feature_names] = dataframe[feature_names].astype(float)
    class_labels = list(pd.unique(dataframe[TARGET_COLUMN]))

    train_frame, test_frame = stratified_split(
        dataframe=dataframe,
        target_column=TARGET_COLUMN,
        test_sample_count=TEST_SAMPLE_COUNT,
        seed=RANDOM_SEED,
    )

    x_train = train_frame[feature_names].to_numpy(dtype=float)
    x_test = test_frame[feature_names].to_numpy(dtype=float)
    y_train_labels = train_frame[TARGET_COLUMN].to_numpy()
    y_test_labels = test_frame[TARGET_COLUMN].to_numpy()

    preprocessor = fit_feature_preprocessor(x_train)
    x_train_scaled = transform_features(x_train, preprocessor)
    x_test_scaled = transform_features(x_test, preprocessor)

    n_clusters = len(class_labels)
    centers_scaled, cluster_labels = kmeans(x_train_scaled, n_clusters=n_clusters, seed=RANDOM_SEED)
    variances = compute_cluster_variances(x_train_scaled, centers_scaled, cluster_labels)

    activations_train = compute_rbf_activations(x_train_scaled, centers_scaled, variances)
    activations_test = compute_rbf_activations(x_test_scaled, centers_scaled, variances)

    class_to_index = {label: index for index, label in enumerate(class_labels)}
    y_train_indices = np.array([class_to_index[label] for label in y_train_labels], dtype=int)
    y_test_indices = np.array([class_to_index[label] for label in y_test_labels], dtype=int)
    y_train = np.eye(len(class_labels), dtype=float)[y_train_indices]
    y_test = np.eye(len(class_labels), dtype=int)[y_test_indices]

    weights, bias, epochs, final_mse = train_output_layer(
        activations=activations_train,
        targets=y_train,
        learning_rate=LEARNING_RATE,
        precision=PRECISION,
    )

    test_outputs = sigmoid(activations_test @ weights + bias)
    test_outputs_postprocessed = postprocess_outputs(test_outputs)
    correct_predictions_mask = np.all(test_outputs_postprocessed == y_test, axis=1)
    correct_predictions = int(np.sum(correct_predictions_mask))
    accuracy = float(np.mean(correct_predictions_mask))
    test_predictions = np.argmax(test_outputs_postprocessed, axis=1)

    confusion_matrix = np.zeros((len(class_labels), len(class_labels)), dtype=int)
    for expected_index, predicted_index in zip(y_test_indices, test_predictions, strict=True):
        confusion_matrix[expected_index, predicted_index] += 1

    centers_original_scale = centers_scaled * preprocessor.std + preprocessor.mean
    cluster_sizes = [int(np.sum(cluster_labels == cluster_index)) for cluster_index in range(n_clusters)]

    clusters: list[dict[str, object]] = []
    for cluster_index in range(n_clusters):
        centers_as_dict = {
            feature_name: float(centers_original_scale[cluster_index, feature_position])
            for feature_position, feature_name in enumerate(feature_names)
        }
        clusters.append(
            {
                "cluster_id": cluster_index + 1,
                "size": cluster_sizes[cluster_index],
                "variance": float(variances[cluster_index]),
                "center_original_scale": centers_as_dict,
                "center_standardized": centers_scaled[cluster_index].round(12).tolist(),
            }
        )

    results = {
        "data_source": dataset.source,
        "feature_names": feature_names,
        "class_labels": class_labels,
        "n_clusters": n_clusters,
        "learning_rate": LEARNING_RATE,
        "precision": PRECISION,
        "preprocessing": {
            "description": preprocessor.description,
        },
        "requested_test_samples": TEST_SAMPLE_COUNT,
        "random_seed": RANDOM_SEED,
        "training_samples": int(len(train_frame)),
        "test_samples": int(len(test_frame)),
        "clusters": clusters,
        "output_layer": {
            "epochs": epochs,
            "final_mse": final_mse,
            "weights": weights.round(12).tolist(),
            "bias": bias.round(12).tolist(),
            "threshold": (-bias).round(12).tolist(),
        },
        "test": {
            "accuracy": accuracy,
            "correct_predictions": correct_predictions,
            "total_samples": int(len(test_frame)),
            "postprocessing": "winner-takes-all (argmax -> one-hot)",
            "confusion_matrix": confusion_matrix.tolist(),
        },
    }

    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    save_report(results)

    print(f"Fonte de dados: {dataset.source}")
    print(f"CSV salvo em: {CSV_PATH}")
    print(f"Relatorio salvo em: {REPORT_PATH}")
    print(f"Resultado bruto salvo em: {RESULTS_PATH}")
    print(f"Epocas ate convergencia: {epochs}")
    print(f"MSE final: {final_mse:.12f}")
    print(f"Taxa de acertos no teste apos o pos-processamento: {accuracy:.6%}")


if __name__ == "__main__":
    main()