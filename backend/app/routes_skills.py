"""Admin endpoints for the Agent Skills registry: what is installed, what would be chosen for a request, and on/off switches."""
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from . import intelligence, skill_registry, skills_store
from .auth import require_admin
from .embeddings import embed_query

router = APIRouter(prefix="/agent-skills", tags=["agent-skills"], dependencies=[Depends(require_admin)])


class SelectIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    budget: int = Field(default=skill_registry.DEFAULT_BUDGET, ge=400, le=20000)   # characters of skill text allowed
    limit: int = Field(default=skill_registry.MAX_SKILLS, ge=3, le=5)


class SkillPatch(BaseModel):
    enabled: bool | None = None
    approved_permissions: list[str] | None = Field(None, max_length=20)


class ToolCheckIn(BaseModel):
    tool: str = Field(min_length=1, max_length=100)
    arguments: dict = Field(default_factory=dict)


async def _listing() -> list[dict]:
    await skills_store.refresh(force=True)
    usage = await skills_store.usage()
    return [{**item, "uses": usage.get(item["id"], {}).get("uses", 0),
             "last_used": usage.get(item["id"], {}).get("last_used"),
             "approved_permissions": usage.get(item["id"], {}).get("approved_permissions", [])}
            for item in skill_registry.discover_skills()]


@router.get("")
async def list_skills():
    installed = await _listing()
    catalog = skill_registry.catalog_entries()
    installed_ids = {item["id"] for item in installed}
    installed_names = {item["name"].lower() for item in installed}
    return {
        "source": "https://github.com/VoltAgent/awesome-agent-skills",
        "note": "The upstream repository is a catalog. Install individual SKILL.md packages to make them active.",
        "installed_count": len(installed),
        "catalog_count": len(catalog),
        "installed": installed,
        "catalog": [
            {**item, "installed": item["id"] in installed_ids or item["id"].split("/")[-1].lower() in installed_names}
            for item in catalog
        ],
    }


@router.get("/installed")
async def installed_skills():
    return {"skills": await _listing()}


@router.post("/select")
async def preview_selection(body: SelectIn):
    """Which skills would be offered to the AI for this request, with the scores, and the exact text that would be added.
    Use it to check that a new skill is found for the questions it should answer."""
    await skills_store.refresh(force=True)
    await skills_store.warm_dense()
    try:
        qv = await embed_query(body.query)
    except Exception:
        qv = None
    profile = intelligence.classify_task(body.query)
    chosen = skill_registry.select_skills(body.query, profile, body.limit, body.budget, qv)
    return {
        "chosen": [{"id": c["id"], "relevance": c["relevance"], "coverage": c["coverage"], "sections": c["sections"],
                    "chars": len(c["content"]), "implicit_dependency": c["implicit_dependency"],
                    "dependencies": c["dependencies"], "requested_permissions": c["requested_permissions"]} for c in chosen],
        "task_profile": profile,
        "scores": skill_registry.explain(body.query, 8, qv, profile),
        "prompt_text": skill_registry.prompt_context(body.query, profile, body.budget, qv, body.limit),
    }


@router.post("/reload")
async def reload_skills():
    """Re-read the skills folder now (it is also checked automatically every few seconds) and refresh the embeddings."""
    skill_registry.invalidate()
    embedded = await skills_store.warm_dense()
    return {"installed": len(skill_registry.discover_skills()), "embedded": embedded}


@router.patch("/{skill_id:path}")
async def set_skill(skill_id: str, body: SkillPatch):
    skill = next((s for s in skill_registry.discover_skills() if s["id"] == skill_id), None)
    if skill is None:
        raise HTTPException(404, "Skill not found")
    if body.approved_permissions is not None:
        requested = set(skill.get("requested_permissions", []))
        approved = set(body.approved_permissions)
        if not approved.issubset(requested):
            raise HTTPException(400, "Only permissions declared in the skill's SKILL.md can be approved")
    if body.enabled is not None:
        await skills_store.set_enabled(skill_id, body.enabled)
    if body.approved_permissions is not None:
        await skills_store.set_approved_permissions(skill_id, sorted(approved))
    state = (await skills_store.usage()).get(skill_id, {})
    return {"id": skill_id, "enabled": state.get("enabled", True),
            "approved_permissions": state.get("approved_permissions", [])}


@router.post("/{skill_id:path}/validate-tool")
async def validate_tool_use(skill_id: str, body: ToolCheckIn):
    """Permission check for a future tool dispatcher. This route validates but never executes the requested tool."""
    return await skills_store.validate_tool_use(skill_id, body.tool, body.arguments)
