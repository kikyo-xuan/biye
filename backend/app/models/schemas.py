from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel


class LoginPayload(BaseModel):
    username: str
    password: str


class RegisterPayload(BaseModel):
    username: str
    password: str
    display_name: str


class UserProfile(BaseModel):
    username: str
    display_name: str
    role: Literal["admin", "user"]


class LoginResponse(BaseModel):
    token: str
    user: UserProfile


class CreateTaskPayload(BaseModel):
    model_family: Literal["AnytimeFormer", "CropClassification", "VegetationIndex", "SalinityIndex"]
    model_version_id: str
    dataset_id: str
    task_type: str
    params: Dict[str, Any]


class RegisterSharedRasterPayload(BaseModel):
    raster_path: Optional[str] = None


class RefreshCropModelPayload(BaseModel):
    dataset_id: Optional[str] = None
    params: Optional[Dict[str, Any]] = None


class DownloadItem(BaseModel):
    name: str
    url: str


class MetricItem(BaseModel):
    label: str
    value: str


class LegendItem(BaseModel):
    label: str
    color: str


class DistributionItem(BaseModel):
    label: str
    value: float


class ChartSeries(BaseModel):
    name: str
    values: List[float]
    color: Optional[str] = None


class ResultChart(BaseModel):
    kind: Literal["line", "bar"]
    title: str
    subtitle: Optional[str] = None
    x_labels: List[str]
    series: List[ChartSeries]


class TimeSliceIndexItem(BaseModel):
    name: str
    image: str
    matrix_download: DownloadItem
    min: float
    max: float
    mean: float
    std: float
    value_range: List[float]


class TimeSliceResult(BaseModel):
    label: str
    matrix_shape: List[int]
    index_items: List[TimeSliceIndexItem]


class TaskResult(BaseModel):
    headline: str
    map_layer: Literal["reconstruction", "classification", "index"]
    metrics: List[MetricItem]
    task_semantics: Optional[
        Literal["completion", "reconstruction", "completion_reconstruction", "classification", "vegetation_index", "salinity_index"]
    ] = None
    chart: Optional[ResultChart] = None
    input_sequence: Optional[List[str]] = None
    input_dates: Optional[List[str]] = None
    input_time_range: Optional[str] = None
    display_date: Optional[str] = None
    display_time_index: Optional[str] = None
    target_time: Optional[str] = None
    output_time_label: Optional[str] = None
    date_source: Optional[Literal["metadata", "filename", "internal_index", "unavailable"]] = None
    date_note: Optional[str] = None
    timeline: Optional[List[str]] = None
    legend: Optional[List[LegendItem]] = None
    distribution: Optional[List[DistributionItem]] = None
    main_image: Optional[str] = None
    secondary_image: Optional[str] = None
    preview_image: Optional[str] = None
    overlay_image: Optional[str] = None
    before_image: Optional[str] = None
    after_image: Optional[str] = None
    reconstruction_image: Optional[str] = None
    reference_image: Optional[str] = None
    difference_image: Optional[str] = None
    comparison_panel: Optional[str] = None
    timeseries_panel: Optional[str] = None
    matrix_preview: Optional[str] = None
    value_range: Optional[List[float]] = None
    generated_dates: Optional[List[str]] = None
    image_gallery: Optional[List[Dict[str, str]]] = None
    table_rows: Optional[List[Dict[str, Any]]] = None
    time_slices: Optional[List[TimeSliceResult]] = None
    source_dataset_id: Optional[str] = None
    runtime_note: Optional[str] = None
    limitations: Optional[List[str]] = None
    downloads: List[DownloadItem]
