import tempfile
from pathlib import Path

from litestar import Litestar, post
from litestar.datastructures import UploadFile
from litestar.enums import RequestEncodingType
from litestar.params import Body
from litestar.exceptions import HTTPException
from dataclasses import dataclass

from pd_estimator import estimate_pd


@dataclass
class PDResult:
    pd_mm: float
    pd_pixels: float
    penny_diameter_pixels: int
    mm_per_pixel: float


@post("/estimate-pd")
async def estimate_pd_endpoint(
    data: UploadFile = Body(media_type=RequestEncodingType.MULTI_PART),
) -> PDResult:
    content = await data.read()
    suffix = Path(data.filename or "upload.jpg").suffix or ".jpg"

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)

    try:
        result = estimate_pd(tmp_path)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    finally:
        tmp_path.unlink(missing_ok=True)

    return PDResult(
        pd_mm=float(result["pd_mm"]),
        pd_pixels=float(result["pd_pixels"]),
        penny_diameter_pixels=int(result["penny_diameter_pixels"]),
        mm_per_pixel=float(result["mm_per_pixel"]),
    )


app = Litestar(route_handlers=[estimate_pd_endpoint])
