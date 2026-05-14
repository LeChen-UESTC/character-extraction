import asyncio
import csv
import random
from pathlib import Path
from urllib.parse import urlparse
import yt_dlp
DATASET_PATH = Path("dataset/compressed_data.csv")
def is_url(path_or_url: str) -> bool:
    """Check if input is a URL or a local path."""
    parsed = urlparse(path_or_url)
    return parsed.scheme in ("http", "https", "ftp", "ftps")


def select_random_dataset_video(dataset_path: Path = DATASET_PATH) -> dict[str, str]:
    """Select one random successful video row from the dataset CSV."""
    with dataset_path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = [
            row
            for row in csv.DictReader(f)
            if row.get("status") == "success" and (row.get("video_url") or row.get("full_video_url"))
        ]

    if not rows:
        raise ValueError(f"No usable video rows found in {dataset_path}")

    return random.choice(rows)


def _download_video_sync(url: str, output_dir: Path = Path("videos")) -> Path:
    """Synchronous video download using yt-dlp."""
    output_dir.mkdir(exist_ok=True)

    ydl_opts = {
        "outtmpl": str(output_dir / "%(id)s.%(ext)s"),
        "format": "bestvideo+bestaudio/best",
        "quiet": False,
        "no_warnings": False,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        video_id = info["id"]
        ext = info["ext"]
        video_path = output_dir / f"{video_id}.{ext}"
        return video_path


async def download_video(url: str, output_dir: Path = Path("videos")) -> Path:
    """Download video using yt-dlp asynchronously."""
    return await asyncio.to_thread(_download_video_sync, url, output_dir)


async def main():
    from backend.core.agents.detection_agent import DetectionAgent
    from backend.core.agents.keyframe_agent import KeyframeAgent
    from backend.core.agents.lead_agent import LeadAgent
    # Detect the YOLO "person" class, not faces. Lower threshold keeps more body shots.
    detection_agent = DetectionAgent(model_name="yolov8m.pt", confidence_threshold=0.7)
    keyframe_agent = KeyframeAgent(
    output_dir=Path("output"),
    max_persons_per_frame=1,
    min_person_area_ratio=0.3,
    max_person_area_ratio=0.9,
    min_person_height_ratio=0.3,
    max_person_height_ratio=0.9,
    enable_face_analysis=True,
    require_face=True,
    min_face_person_height_ratio=0.01,
    max_face_person_height_ratio=0.5,
    time_threshold=1.0,
)
    lead_agent = LeadAgent(detection_agent, keyframe_agent)

    selected_video = select_random_dataset_video()
    video_source = selected_video.get("video_url") or selected_video["full_video_url"]
    video_id = f"{selected_video['book_id']}_ep{selected_video['episode_num']}"

    print("随机抽中的视频:")
    print(f"剧本名: {selected_video.get('剧本名')}")
    print(f"集数: {selected_video.get('episode_num')}")
    print(f"视频地址: {video_source}")

    video_path: Path
    if is_url(video_source):
        print(f"正在下载视频: {video_source}")
        video_path = await download_video(video_source)
        print(f"视频已下载到: {video_path}")
    else:
        video_path = Path(video_source)

    result = await lead_agent.process_video(
        video_path=video_path,
        video_id=video_id,
        config={
            "sample_rate": 1,
            "max_frames": 200,
        },
    )

    print(f"提取了 {result.keyframes_extracted} 个关键帧")
    print(f"输出目录: {result.keyframe_dir}")


if __name__ == "__main__":
    asyncio.run(main())
