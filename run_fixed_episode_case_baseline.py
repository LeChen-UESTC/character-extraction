import asyncio
from pathlib import Path

from run import download_video, is_url

FIXED_VIDEO_URL = (
    "https://tosv.byted.org/obj/novel-qa-video/dataset-pipeline/test/upload/compressed_video/manual_local/20260512_174749_3ba184f0d6/第2集_20260512_174749_3ba184f0d6.mp4"
)
FIXED_VIDEO_ID = "baseline2"
async def main():
    from backend.core.agents.detection_agent import DetectionAgent
    from backend.core.agents.keyframe_agent import KeyframeAgent
    from backend.core.agents.lead_agent import LeadAgent

    # Keep all processing parameters identical to run.py.
    detection_agent = DetectionAgent(model_name="yolov8m.pt", confidence_threshold=0.6)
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
    )
    lead_agent = LeadAgent(detection_agent, keyframe_agent)

    video_source = FIXED_VIDEO_URL

    print("固定测试视频:")
    print("剧本 ID: 7611091205673192510")
    print("集数: 35")
    print(f"视频地址: {video_source}")

    video_path: Path
    if is_url(video_source):
        print(f"正在下载视频: {video_source}")
        video_path = await download_video(video_source)
        print(f"视频已下载到: {video_path}")
    else:
        video_path = Path(video_source)

    last_progress = {}

    def print_progress(stage: str, progress: int) -> None:
        if last_progress.get(stage) == progress:
            return
        last_progress[stage] = progress
        if progress == 0 or progress == 100 or progress % 10 == 0:
            print(f"{stage}: {progress}%")

    print("开始人物检测和关键帧筛选...")
    result = await lead_agent.process_video(
        video_path=video_path,
        video_id=FIXED_VIDEO_ID,
        config={
            "sample_rate": 1,
            "max_frames": 200,
        },
        progress_callback=print_progress,
    )

    print(f"提取了 {result.keyframes_extracted} 个关键帧")
    print(f"输出目录: {result.keyframe_dir}")


if __name__ == "__main__":
    asyncio.run(main())
