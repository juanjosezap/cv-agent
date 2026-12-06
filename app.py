"""Vercel / `fastapi dev` entrypoint: the single real app instance."""

from cv_agent.app import create_app

app = create_app()
