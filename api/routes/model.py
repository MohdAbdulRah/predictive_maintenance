import json
from pathlib import Path
from fastapi import APIRouter

from api import service as svc
from database.connection import session_scope

router = APIRouter(prefix="/api/model", tags=["model"])


@router.get("/status")
def status():
    with session_scope() as s:
        out = {}
        for stage, art in (("anomaly", "anomaly_detector"), ("failure", "failure_predictor"), ("rul", "rul_estimator")):
            reg = svc.latest_registry(s, stage)
            exists = (svc.ART / f"{art}.joblib").exists()
            out[stage] = {
                "status": ("trained" if exists else (reg["status"] if reg else svc.NOT_TRAINED)),
                "artifact_present": exists,
                "trained_at": reg["trained_at"] if reg else None,
                "registry": reg,
            }

        ai4i_models = []
        meta_path = svc.ART / "nb_models_meta.json"
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                best_name = meta.get("best_model_name")
                for name, info in meta.get("all_models", {}).items():
                    art_name = Path(info.get("artifact", "")).name
                    art_exists = bool(art_name) and (svc.ART / art_name).exists()
                    vm = info.get("val_metrics", {})
                    ai4i_models.append({
                        "name": name,
                        "artifact": art_name,
                        "artifact_present": art_exists,
                        "is_best": name == best_name,
                        "roc_auc": round(float(vm.get("roc_auc", 0.0)), 4),
                        "accuracy": round(float(vm.get("accuracy", 0.0)), 4),
                        "threshold": info.get("threshold"),
                    })
            except Exception:
                pass

        return {"stages": out, "ai4i_models": ai4i_models, "generated_at": svc.now_iso()}
