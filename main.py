"""CLI entry point for the two-agent RAG system.

    python main.py "What is the policy on international travel?"
    python main.py --show-context "How do I claim expenses?"
    python main.py --demo
    python main.py                # interactive
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule

from agentic_rag.config import get_settings
from agentic_rag.pipeline import PipelineResult, answer

# Windows consoles default to cp1252, which cannot encode characters the model
# uses freely (non-breaking hyphens, typographic quotes). Without this, printing
# an otherwise correct answer raises UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

console = Console()

# Chosen to exercise different retrieval shapes: a single-section lookup, a
# multi-part question needing several searches, an operational lookup, and one
# question the knowledge base deliberately does not answer.
DEMO_QUESTIONS = [
    "What is the policy on international travel?",
    "I stayed in a hotel in Tokyo and took a 300 baht taxi without a receipt. "
    "What can I claim, and how long do I have to file it?",
    "Our production system is down. How fast will support respond and when does "
    "it get escalated?",
    "Does the company reimburse tuition fees for a master's degree?",
]


def _render(result: PipelineResult, show_context: bool) -> None:
    console.print()
    console.print(Panel(result.question, title="Question", border_style="cyan"))

    if show_context:
        searches = "\n".join(f"  {i}. {q}" for i, q in enumerate(result.searches, 1))
        console.print(
            Panel(
                f"[bold]Searches run:[/bold]\n{searches}\n\n"
                f"[bold]Merged context:[/bold]\n{result.context}",
                title="Data Retriever output",
                border_style="yellow",
            )
        )

    console.print(
        Panel(
            Markdown(result.answer),
            title="Final answer (Report Generator output)",
            border_style="green",
        )
    )
    console.print(f"[dim]{result.elapsed_seconds:.1f}s[/dim]")


_STAGE_LABELS = {
    "retrieving": "[dim]step 1 of 2 — Data Retriever searching...[/dim]",
    "writing": "[dim]step 2 of 2 — Report Generator writing...[/dim]",
}


async def _ask(question: str, show_context: bool, quiet: bool = True) -> None:
    if quiet:
        # Spinner and log lines fight over the same line; skip it when the user
        # asked to see the retriever's searches. Each stage is a separate model
        # call of ten seconds or more, so name the one currently running —
        # otherwise a slow answer looks like a hang.
        with console.status(_STAGE_LABELS["retrieving"]) as status:
            result = await answer(
                question,
                on_stage=lambda stage: status.update(_STAGE_LABELS[stage]),
            )
    else:
        result = await answer(question)
    _render(result, show_context)


async def _run_demo(show_context: bool, quiet: bool = True) -> None:
    for index, question in enumerate(DEMO_QUESTIONS, start=1):
        console.print(Rule(f"Demo query {index} of {len(DEMO_QUESTIONS)}"))
        await _ask(question, show_context, quiet)


async def _interactive(show_context: bool, quiet: bool = True) -> None:
    console.print(
        Panel(
            "Ask a question about the knowledge base.\n"
            "[dim]Type 'context' to toggle showing retrieved snippets, "
            "'exit' or Ctrl+C to quit.[/dim]",
            title="Siam Nova knowledge assistant",
            border_style="cyan",
        )
    )
    while True:
        try:
            question = console.input("\n[bold cyan]>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]bye[/dim]")
            return

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            console.print("[dim]bye[/dim]")
            return
        if question.lower() == "context":
            show_context = not show_context
            console.print(f"[dim]show-context = {show_context}[/dim]")
            continue

        await _ask(question, show_context, quiet)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Two-agent RAG over a local knowledge base.",
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="Question to answer. Omit for interactive mode.",
    )
    parser.add_argument(
        "-c",
        "--show-context",
        action="store_true",
        help="Also print the raw snippets the Data Retriever found.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run the built-in demo questions.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        help="Snippets returned per search (overrides TOP_K).",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Log each search the retriever performs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="[%(levelname)s] %(name)s: %(message)s",
    )

    try:
        settings = get_settings()
    except Exception as exc:  # pydantic ValidationError and friends
        console.print(f"[red]Configuration error:[/red] {exc}")
        console.print("[dim]Copy .env.example to .env and set your API key.[/dim]")
        return 2

    if args.top_k:
        settings.TOP_K = args.top_k

    quiet = not args.verbose
    try:
        if args.demo:
            asyncio.run(_run_demo(args.show_context, quiet))
        elif args.question:
            asyncio.run(_ask(args.question, args.show_context, quiet))
        else:
            asyncio.run(_interactive(args.show_context, quiet))
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/red]")
        return 2
    except KeyboardInterrupt:
        console.print("\n[dim]interrupted[/dim]")
        return 130

    return 0


if __name__ == "__main__":
    sys.exit(main())
