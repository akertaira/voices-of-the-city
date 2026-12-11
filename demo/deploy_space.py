"""Upload the static Space (space_static/) to Hugging Face.

Usage:  python demo/export_static.py && python demo/deploy_space.py
Asks for a Hugging Face write token on first run (input is hidden; or set HF_TOKEN) and
creates the Space <your-username>/voices-of-the-city if it does not exist. Static Spaces run
on free hosting; the Gradio build (demo/build_space.py) needs paid Space hardware.
"""

from pathlib import Path

from huggingface_hub import HfApi, get_token, login

SPACE_NAME = "voices-of-the-city"
BUILD = Path(__file__).resolve().parents[1] / "space_static"


def main() -> None:
    if not (BUILD / "index.html").exists():
        raise SystemExit("space_static/ is empty: run python demo/export_static.py first")
    if get_token() is None:
        login()
    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{SPACE_NAME}"
    api.create_repo(repo_id, repo_type="space", space_sdk="static", exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="space",
        folder_path=BUILD,
        ignore_patterns=[".git/*", "check_cases.json"],
        commit_message="Deploy browser demo of the router",
    )
    print(f"Done: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
