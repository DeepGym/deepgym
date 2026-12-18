"""Episode routes: store finished trajectories and replay them frame by frame."""

from __future__ import annotations

import binascii
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, Request, Response, status

from deepgym.console.deps import EpisodeStoreDep
from deepgym.console.schemas import (
    EpisodeCreate,
    EpisodeDetail,
    EpisodePage,
    EpisodeSummary,
    EpisodeVerdict,
)
from deepgym.console.shown import ui_shows
from deepgym.console.trace_views import SCREENSHOT_HEADERS, with_screenshot_urls
from deepgym.labels import SQLITE_MAX_INT

router = APIRouter(prefix='/episodes', tags=['episodes'])


@router.post('', response_model=EpisodeSummary, status_code=status.HTTP_201_CREATED)
def create_episode(body: EpisodeCreate, episodes: EpisodeStoreDep) -> EpisodeSummary:
    """Store a trajectory (and optional final result) for replay, redacted as
    ``record_episode`` stores one; one that redaction fails on is refused, not stored."""
    try:
        return episodes.add(body.trajectory, body.result, environment=body.environment)
    except binascii.Error as exc:
        raise HTTPException(
            status_code=422,
            detail=f'A screenshot is not valid base64: {exc}',
        ) from exc
    except ValueError as exc:  # add() stores nothing when it raises
        raise HTTPException(
            status_code=422,
            detail='The episode was not stored: redacting or storing it failed '
            f'({type(exc).__name__})',
        ) from exc


@router.get('', response_model=EpisodePage)
def list_episodes(
    episodes: EpisodeStoreDep,
    environment: str | None = None,
    verdict: EpisodeVerdict | None = None,
    offset: int = Query(0, ge=0, le=SQLITE_MAX_INT),
    limit: int | None = Query(None, ge=1, le=SQLITE_MAX_INT),
) -> EpisodePage:
    """List the newest matching episodes the UI shows a page at a time (every one without
    *limit*), with the total and every environment that has episodes shown."""
    return episodes.page(environment, verdict, offset, limit)


@router.get('/{episode_id}', response_model=EpisodeDetail)
def get_episode(episode_id: str, request: Request, episodes: EpisodeStoreDep) -> EpisodeDetail:
    """Return an episode's frames (observation text, action, reward), its result and, when
    it was recorded from a trace, that trace, each screenshot replaced by the URL of
    ``/traces/{id}/steps/{n}/screenshot``.

    Raises:
        HTTPException: 404 for an unknown episode, and for one the UI doesn't show.
    """
    episode = episodes.get(episode_id)
    if episode is None or not ui_shows(episode.has_verdict, episode.error_type):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f'Episode {episode_id} not found'
        )
    trace = episode.trace
    if trace is None:
        return episode
    # The trace route serves a screenshot by trace step. The frame route here numbers replay
    # frames, which stop matching the steps once an action is rejected.
    shown = with_screenshot_urls(
        trace,
        lambda step: request.app.url_path_for(
            'get_trace_screenshot', trace_id=trace.trace_id, index=step
        ),
    )
    return episode.model_copy(update={'trace': shown})


@router.get('/{episode_id}/frames/{frame}/screenshot', response_class=Response)
def get_screenshot(
    episode_id: str,
    frame: Annotated[int, Path(ge=0, le=SQLITE_MAX_INT)],
    episodes: EpisodeStoreDep,
) -> Response:
    """Return the PNG screenshot shown at one frame. A browser may keep it
    (``SCREENSHOT_HEADERS``): an episode's frames are stored once."""
    png = episodes.screenshot(episode_id, frame)
    if png is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail='No screenshot')
    return Response(content=png, media_type='image/png', headers=SCREENSHOT_HEADERS)
