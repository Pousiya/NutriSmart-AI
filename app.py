"""Local entrypoint to launch the NutriSmart AI Gradio web application."""

import os

import gradio as gr

from nutrismart.ui.app import APP_CSS, build_app

if __name__ == "__main__":
    demo = build_app()
    demo_pw = os.environ.get("DEMO_PASSWORD", "").strip()
    auth = ("user", demo_pw) if demo_pw else None
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        auth=auth,
        theme=gr.themes.Soft(primary_hue="green", secondary_hue="orange"),
        css=APP_CSS,
    )
