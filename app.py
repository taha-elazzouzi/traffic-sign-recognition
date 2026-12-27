import pandas as pd
import streamlit as st
from PIL import Image
from src.data.preprocessing import InvalidImageError, load_image
from src.inference.predictor import Predictor, default_checkpoint
from src.models.model_factory import DISPLAY_NAMES, MODEL_NAMES
from src.utils.config import load_config, resolve, run_name

st.set_page_config(page_title="Traffic sign recognition", layout="wide")

DATASET_LABELS = {"Allemagne": "allemagne", "Maroc": "maroc"}
with st.sidebar:
    dataset_label = st.segmented_control(
        "Dataset", list(DATASET_LABELS), key="dataset", default="Allemagne",
        required=True)
dataset_key = DATASET_LABELS[dataset_label]
cfg = load_config(dataset=dataset_key)
RUN = run_name(cfg)
model_dir = resolve("artifacts/models") / RUN
trained = (["best"] if (model_dir / "best.pt").exists() else [])
trained += [m for m in MODEL_NAMES if (model_dir / f"{m}.pt").exists()]


@st.cache_resource
def predictor(name, dataset):
    selected_cfg = load_config(dataset=dataset)
    return Predictor(default_checkpoint(selected_cfg, name),
                     selected_cfg["inference"]["confidence_threshold"])


def home():
    st.title("Traffic sign recognition")
    label = "German" if dataset_key == "allemagne" else "Moroccan"
    st.write(f"Classifies a cropped photo of a {label} traffic sign with PyTorch. "
             "It does not locate signs inside a full street scene.")
    st.subheader("Recognised classes")
    names = cfg["data"].get("class_names")
    ids = cfg["data"].get("class_ids")
    selected = cfg["data"]["classes"]
    if names is None or ids is None or selected == "all":
        st.info("Run the preparation command for this dataset.")
    else:
        name_map = dict(zip(ids, names))
        st.write(", ".join(name_map[c] for c in selected))


def dataset():
    st.title("Dataset explorer")
    path = resolve(cfg["data"]["processed_dir"]) / "manifest.csv"
    if not path.exists():
        st.info("Run `python -m src.data.prepare` first.")
        return
    m = pd.read_csv(path, keep_default_na=False)
    selected = cfg["data"]["classes"]
    if selected != "all":
        m = m[m.class_id.isin(selected)]
    names = cfg["data"].get("class_names")
    ids = cfg["data"].get("class_ids")
    if names is None or ids is None:
        st.error("Class metadata is missing. Run the preparation command.")
        return
    name_map = dict(zip(ids, names))
    st.metric("Images in selected classes", f"{len(m):,}")
    counts = m.groupby([m.class_id.map(name_map), "split"]).size().unstack(fill_value=0)
    st.bar_chart(counts, alt="Image counts by class and split")
    cols = st.columns(5)
    for i, (cid, g) in enumerate(m.groupby("class_id")):
        cols[i % 5].image(Image.open(resolve(g.loc[g.width.idxmax()].path)).resize((128, 128)),
                          caption=name_map[cid],
                          alt=f"Example of the {name_map[cid]} class")


def recognise():
    st.title("Image recognition")
    if not trained:
        st.error("No trained model found. Train one first.")
        return
    name = st.selectbox("Model", trained, format_func=DISPLAY_NAMES.get)
    source = st.segmented_control(
        "Source", ["Upload", "Webcam snapshot"], default="Upload", required=True)
    file = (st.file_uploader("Cropped sign image", type=["png", "jpg", "jpeg", "ppm", "bmp", "webp"])
            if source == "Upload" else st.camera_input("Fill the frame with the sign"))
    if not file:
        return
    try:
        image = load_image(file)
        with st.spinner("Classifying"):
            result = predictor(name, dataset_key).predict(image)
    except (InvalidImageError, ValueError) as exc:
        st.error(str(exc))
        return
    left, right = st.columns(2)
    left.image(image, width=300, alt="Uploaded cropped traffic sign")
    with right:
        if result.uncertain:
            st.warning(f"Uncertain. Closest match: {result.best.name} ({result.best.confidence:.1f}%)")
        else:
            st.success(f"{result.best.name} ({result.best.confidence:.1f}%)")
        st.write(result.best.description)
        st.dataframe(pd.DataFrame([(c.name, round(c.confidence, 2)) for c in result.top],
                                  columns=["Top 3", "Confidence %"]), hide_index=True,
                     alt="Top three predicted classes")
    st.bar_chart(pd.Series(result.probabilities, name="Probability %"), horizontal=True,
                 alt="Probability for every recognised class")


def performance():
    st.title("Model performance")
    out = resolve("artifacts/evaluation") / RUN
    figures = resolve("artifacts/figures") / RUN
    if not (out / "comparison.csv").exists():
        st.info("Run `python -m src.evaluation.evaluator` first.")
        return
    st.dataframe(pd.read_csv(out / "comparison.csv"), hide_index=True,
                 alt="Test performance comparison")
    model_options = [m for m in trained if m != "best"]
    if not model_options:
        st.info("No model-specific evaluation is available.")
        return
    name = st.selectbox("Model", model_options, format_func=DISPLAY_NAMES.get)
    for suffix in ("curves", "confusion_matrix", "errors"):
        if (figures / f"{name}_{suffix}.png").exists():
            st.image(str(figures / f"{name}_{suffix}.png"),
                     alt=f"{DISPLAY_NAMES[name]} {suffix.replace('_', ' ')}")


st.navigation([st.Page(home, title="Home", default=True), st.Page(dataset, title="Dataset explorer"),
               st.Page(recognise, title="Image recognition"),
               st.Page(performance, title="Model performance")]).run()
