"""Markdown rendering for tool responses.

Every `@mcp.tool` wrapper calls one of these to convert its impl's
structured dict into the string the LLM consumes. Kept separate from
the impls so the dict shape is independently testable and the Python
scripting layer (`from web_search_mcp.tools.search import search_impl`) gets untouched dicts.
"""

from collections import defaultdict

import mdformat

from web_search_mcp.common import _normalize_url


def _render_markdown(sections: list[str]) -> str:
    raw = "\n\n".join(section for section in sections if section)
    return mdformat.text(raw).rstrip()


def _chunk_range(ids: list[int]) -> str | None:
    """Render chunk ids as comma-joined compact ranges.

    Consecutive runs collapse to `a..b`; gaps are preserved so a caller
    reading `5, 30, 60` knows those three chunks were pulled — not
    everything between them (which `5..60` would imply).
    """
    if not ids:
        return None
    ordered = sorted(set(ids))
    spans: list[str] = []
    start = prev = ordered[0]
    for n in ordered[1:]:
        if n == prev + 1:
            prev = n
            continue
        spans.append(str(start) if start == prev else f"{start}..{prev}")
        start = prev = n
    spans.append(str(start) if start == prev else f"{start}..{prev}")
    return ", ".join(spans)


def _render_kv_block(items: list[tuple[str, str | None]]) -> str:
    lines = [f"{key}: {value}" for key, value in items if value]
    return "\n".join(lines)


def _render_issues_block(label: str, lines: list[str]) -> str | None:
    """Render an issues/warnings block as a label followed by a bullet list.

    mdformat normalizes this to `label:` then a blank line then an
    unindented list, which is more readable than one long semicolon-
    joined line once there's more than one issue.
    """
    if not lines:
        return None
    bullets = "\n".join(f"- {line}" for line in lines)
    return f"{label}:\n{bullets}"


def _document_meta_line(r: dict) -> str | None:
    meta_parts: list[str] = []
    file_type = r.get("file_type")
    content_type = r.get("content_type")
    if file_type and file_type != "html":
        meta_parts.append(f"type: {file_type}")
    elif content_type and content_type != "text/html":
        meta_parts.append(f"content_type: {content_type}")

    shown_chunk_ids = r.get("shown_chunk_ids", []) or []
    total_chunks = r.get("total_chunks")
    chunk_mode = r.get("chunk_mode")
    if total_chunks:
        chunk_span = _chunk_range(shown_chunk_ids)
        if chunk_span:
            meta_parts.append(f"chunks: {chunk_span} of 0..{total_chunks - 1}")
        elif chunk_mode == "document":
            meta_parts.append(f"chunks: 0..{total_chunks - 1}")
    if chunk_mode in {"relevant", "document", "selected"}:
        meta_parts.append(f"mode: {chunk_mode}")

    total_chars = r.get("total_chars")
    chars_shown = r.get("chars_shown", len(r.get("content", "")))
    if total_chars and chars_shown:
        suffix = " shown" if r.get("truncated") else ""
        meta_parts.append(f"{chars_shown:,} of {total_chars:,} chars{suffix}")
    if not meta_parts:
        return None
    return " | ".join(meta_parts)


def _search_issue_line(warning: dict) -> str:
    warning_type = warning.get("type")
    detail = warning.get("detail", str(warning))
    if warning_type == "scrape_failed":
        return f"partial scrape: {detail} — snippet used instead"
    if warning_type == "low_relevance_filtered":
        return f"filtered low-relevance results: {detail}"
    if warning_type == "search_failed":
        source = warning.get("source") or "backend"
        return f"search failed via {source}: {detail}"
    if warning_type == "rerank_failed":
        return f"reranker failed: {detail}"
    if warning_type == "engine_unresponsive":
        return f"upstream engine unavailable: {detail}"
    if warning_type == "no_results":
        return "no results found"
    return detail


def _tree_line(entry: dict) -> str:
    title = entry.get("title") or entry.get("link_text") or entry.get("url", "")
    url = entry.get("url", "")
    depth = entry.get("depth", 0)
    indent = "  " * depth
    suffix = " (ext)" if entry.get("link_type") == "external" else ""
    return f"{indent}- [{title}]({url}){suffix}"


def _tree_block(entries: list[dict]) -> str:
    return "\n".join(_tree_line(entry) for entry in entries)


def _first_search_page(response: dict) -> dict:
    """Budget one passage per leading result and a short preview for the rest."""
    def preview(text: str, limit: int) -> str:
        text = " ".join(text.split())
        return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"

    results = []
    for rank, result in enumerate(response["results"], 1):
        item = dict(result)
        passages = item["passages"]
        snippet = item.pop("snippet", None)
        content = item.pop("content", None)
        snippet = snippet or content
        if rank <= 3 and passages:
            item["passages"] = [passages[0] | {"text": preview(passages[0]["text"], 700)}]
        else:
            item["passages"] = []
            if not snippet and passages:
                snippet = passages[0]["text"]
            if snippet:
                item["snippet"] = preview(snippet, 240)
        results.append(item)
    return response | {"results": results}


def _format_search_results(response: dict) -> str:
    """Format search response as markdown for LLM consumption."""
    parts = [("query", response["query"])]
    if response.get("time_range"):
        parts.append(("time_range", response["time_range"]))
    meta = response.get("meta", {})
    parts.append(("results", str(meta.get("num_results_returned", len(response.get("results", []))))))
    header = _render_kv_block(parts)
    warnings = meta.get("warnings", [])
    issues_block = _render_issues_block(
        "issues", [_search_issue_line(w) for w in warnings]
    )

    sections = [header]
    next_actions = meta.get("next_actions") or []
    if next_actions:
        sections.append("next:\n" + "\n".join(f"- {line}" for line in next_actions))
    if issues_block:
        sections.append(issues_block)
    for r in response.get("results", []):
        title = r.get("title", "Untitled")
        url = r.get("url", "")
        content = r.get("content") or r.get("snippet", "")
        meta_parts: list[str] = []
        rank = r.get("rank")
        title_prefix = f"{rank}. " if isinstance(rank, int) else ""
        domain = r.get("domain")
        if domain:
            meta_parts.append(domain)
        source_type = r.get("source_type")
        if source_type and source_type != "web":
            meta_parts.append(source_type)
        metadata = r.get("metadata") or {}
        if isinstance(metadata, dict) and metadata.get("date"):
            meta_parts.append(str(metadata["date"]))
        if isinstance(metadata, dict) and metadata.get("reference_version"):
            version = metadata["reference_version"]
            meta_parts.append(f"docs v{version}" if version[0].isdigit() else version)
        if r.get("scraped") is False:
            meta_parts.append("snippet")
        else:
            meta_parts.append("scraped")
        meta_line = "_{}_".format(" | ".join(meta_parts)) if meta_parts else ""
        section_lines = [f"## {title_prefix}[{title}]({url})"]
        if meta_line:
            section_lines.append(meta_line)
        passages = r.get("passages") or []
        if passages:
            evidence_lines = []
            for passage in passages:
                if isinstance(passage, dict):
                    text = passage.get("text", "")
                    citation = passage.get("citation")
                    prefix = f"[{citation}] " if citation else ""
                else:
                    text = str(passage)
                    prefix = ""
                evidence_lines.append(f"- {prefix}{text}")
            section_lines.append("\n".join(evidence_lines))
        elif content:
            section_lines.append(content)
        if isinstance(rank, int) and rank <= 3 and r.get("resource_uri"):
            section_lines.append(f"[Read evidence]({r['resource_uri']})")
        sections.append("---")
        sections.append("\n\n".join(section_lines))

    return _render_markdown(sections)


def _format_extract_results(response: dict) -> str:
    """Format extract response as markdown."""
    parts: list[tuple[str, str | None]] = []
    if response.get("query"):
        parts.append(("query", response["query"]))
    results = response.get("results", [])
    meta = response.get("meta", {})
    succeeded = meta.get("urls_succeeded", sum(1 for r in results if r.get("status") == "ok"))
    failed = meta.get("urls_failed", sum(1 for r in results if r.get("status") != "ok"))
    single_result = results[0] if len(results) == 1 else None
    if len(results) != 1 or failed:
        parts.append(("succeeded", str(succeeded)))
    if failed:
        parts.append(("failed", str(failed)))
    if single_result is not None:
        meta_line = _document_meta_line(single_result)
        if meta_line:
            parts.append(("document", meta_line))
    header = _render_kv_block(parts) if parts else ""

    sections = [header] if header else []
    for r in results:
        sections.append("---")
        sections.append(_format_document_section(r, show_meta_inline=single_result is None))

    return _render_markdown(sections)


def _format_document_section(r: dict, *, show_meta_inline: bool = True) -> str:
    """Render one extracted-document section as markdown.

    Shared by the extract + crawl formatters. Surfaces compact metadata
    about content type, chunk coverage, and content length."""
    title = r.get("title") or "Untitled"
    url = r.get("url", "")
    content = r.get("content", "")
    status = r.get("status", "")
    if status == "error":
        metadata = r.get("metadata") or {}
        error = r.get("error") or metadata.get("error") or metadata.get("diagnostic") or "extraction failed"
        section = f"## [{title}]({url})\n\n**Error:** {error}"
    elif status == "unsupported":
        file_type = r.get("file_type") or "file"
        reason = r.get("error") or f"{file_type} extraction is not supported yet"
        section = (
            f"## [{title}]({url})\n\n"
            f"**Unsupported:** `{file_type}` content could not be extracted locally.\n\n"
            f"{reason}"
        )
    elif content:
        notice = "\n\n_[truncated]_" if r.get("truncated") else ""
        section = f"## [{title}]({url})\n\n{content}{notice}"
    else:
        section = f"## [{title}]({url})"

    if show_meta_inline:
        meta_line = _document_meta_line(r)
    else:
        meta_line = None
    if meta_line:
        if content or status in {"error", "unsupported"}:
            section = section.replace("\n\n", f"\n\n_{meta_line}_\n\n", 1)
        else:
            section += f"\n\n_{meta_line}_"
    return section


def _format_map_results(response: dict) -> str:
    """Format map response as a site tree."""
    sections: list[str] = []
    meta = response.get("meta", {})
    warnings = meta.get("warnings", [])
    warn_block = _render_issues_block(
        "warnings", [w.get("detail", str(w)) for w in warnings]
    )
    if warn_block:
        sections.append(warn_block)
        sections.append("---")
    results = response.get("results", [])
    if meta.get("limit_reached"):
        sections.append(f"URL limit reached ({len(results)} shown).")
    sections.append(_tree_block(_map_tree_order(results)))

    return _render_markdown(sections)


def _map_tree_order(results: list[dict]) -> list[dict]:
    """Group breadth-first discovery results by their actual parent for display."""
    if not results:
        return []
    root = results[0]
    by_url = {_normalize_url(entry["url"]): entry for entry in results}
    children: dict[str, list[dict]] = defaultdict(list)
    for entry in results[1:]:
        parent = by_url.get(_normalize_url(entry.get("discovered_from") or ""), root)
        if parent["depth"] >= entry["depth"]:
            parent = root
        children[parent["url"]].append(entry)

    def walk(entry: dict, depth: int):
        yield entry | {"depth": depth}
        for child in children[entry["url"]]:
            yield from walk(child, depth + 1)

    return list(walk(root, 0))


def _format_crawl_results(response: dict) -> str:
    """Format crawl response as summary + map block + flat document sections."""
    meta = response.get("meta", {})
    warnings = meta.get("warnings", [])
    sections: list[str] = []
    warn_block = _render_issues_block(
        "warnings", [w.get("detail", str(w)) for w in warnings]
    )
    if warn_block:
        sections.append(warn_block)

    summary = _render_kv_block([
        ("query", response.get("query")),
        ("discovered", str(meta.get("urls_discovered", 0))),
        ("extracted", str(meta.get("urls_succeeded", 0))),
        ("failed", str(meta.get("urls_failed", 0)) if meta.get("urls_failed") else None),
        ("sparse", "yes" if meta.get("sparse") else None),
        ("sparsity", meta.get("sparsity_reason")),
    ])
    if summary:
        sections.append(summary)

    tree = _tree_block(response.get("results", []))
    if tree:
        sections.append("map:\n" + tree)

    for r in response.get("results", []):
        sections.append("---")
        sections.append(_format_document_section(r))

    return _render_markdown(sections)
