"""App settings, loaded from environment variables or backend/.env."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "Capstone API"
    # Websites allowed to call the API from a browser, comma-separated, e.g.
    # https://michaelboelens37.github.io for the hosted website (web/). Native
    # NativeScript requests and `npm run dev` (which proxies /api) don't need it.
    cors_origins: str = ""

    # Person detection (POST /api/detect).
    # A bare name like "yolo11n.pt" is downloaded by Ultralytics on first use;
    # or point this at an existing file, e.g. ../personDetect/yolo11n.pt
    yolo_model_path: str = "yolo11n.pt"
    # Minimum confidence for a box to count. 0.25 matches personDetect/ scripts.
    detection_confidence: float = Field(default=0.25, ge=0.0, le=1.0)
    # Experiment log. Relative paths are resolved from backend/.
    detections_csv_path: str = "data/detections.csv"
    # Largest decoded image accepted, in bytes.
    max_image_bytes: int = 10_000_000

    # Pattern analysis (POST /api/analyze) runs Ishika's pipeline in model/.
    # Relative paths are resolved from backend/.
    analysis_model_dir: str = "../model"
    # Every PNG/JPEG in here is printed on the person's clothing and tested.
    analysis_patterns_dir: str = "../model/best_patterns"

    db_host: str
    db_port: int = 5432
    db_name: str = "postgres"
    db_user: str
    db_password: str

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
