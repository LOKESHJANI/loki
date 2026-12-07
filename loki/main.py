"""Entry point.

    python -m loki          # voice mode (push Enter to talk)
    python -m loki --text   # type instead of talking
"""
from __future__ import annotations

import argparse
import time

from .agent import Agent
from .brain import BrainConfigError, describe_brain, make_brain
from .config import settings
from .tools.remember import get_memory

EXIT_WORDS = {"exit", "quit", "goodbye", "bye loki", "goodbye loki"}

DIM, CYAN, YELLOW, RESET = "\033[2m", "\033[36m", "\033[33m", "\033[0m"


def confirm_in_terminal(name: str, args: dict) -> bool:
    """Human-in-the-loop check. Always typed, even in voice mode, so a
    misheard word can never approve a dangerous action."""
    print(f"\n{YELLOW}LOKI wants to run {name}:{RESET}")
    print(format_action(args))
    return input("Allow? [y/N] ").strip().lower() in {"y", "yes"}


def format_action(args: dict) -> str:
    """Show every argument in full, one per line, so you see exactly what will happen
    (e.g. the precise recipient address and the whole email body)."""
    lines = []
    for key, value in args.items():
        text = str(value)
        if "\n" in text:
            text = "\n".join("      " + line for line in text.splitlines())
            lines.append(f"  {key}:\n{text}")
        else:
            lines.append(f"  {key}: {text}")
    return "\n".join(lines)


def show_event(kind: str, text: str) -> None:
    prefix = {"tool": "->", "result": "<-", "memory": "remembered:"}.get(kind, "..")
    print(f"{DIM}  {prefix} {text}{RESET}")


def wake_turn(listener, speaker) -> str:
    """Wait for 'Hey LOKI', then get the command (same breath, or after a chime)."""
    print(f"{DIM}[waiting for 'Hey {settings.wake_word.upper()}']{RESET}")
    try:
        command = listener.listen_for_wake(settings.wake_word)
        if not command:
            speaker.chime()
            print(f"{DIM}listening...{RESET}")
            command = listener.listen()
    except KeyboardInterrupt:
        raise
    except Exception as e:  # mic glitches shouldn't kill LOKI
        print(f"{YELLOW}Microphone error ({e}). Type your message instead.{RESET}")
        return input("you: ")
    print(f"you: {command}")
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description="LOKI personal AI agent")
    parser.add_argument("--text", action="store_true", help="type instead of using the microphone")
    parser.add_argument("--quiet", action="store_true", help="don't speak replies aloud")
    parser.add_argument("--web", action="store_true", help="open the browser dashboard instead of the terminal")
    parser.add_argument("--wake", action="store_true", help=f"hands-free: say 'Hey {settings.wake_word.upper()}' to talk")
    args = parser.parse_args()
    if args.wake and args.text:
        parser.error("--wake needs the microphone; don't combine it with --text")
    if args.web:
        from .server import serve

        serve(settings.web_port)
        return

    try:
        brain = make_brain(settings)
    except BrainConfigError as e:
        raise SystemExit(f"{YELLOW}{e}{RESET}")

    agent = Agent(
        brain=brain,
        confirm=confirm_in_terminal,
        max_steps=settings.max_steps,
        on_event=show_event,
        memory=get_memory(),
    )

    from .voice.speak import Speaker

    speaker = Speaker(settings.voice)
    listener = None
    if not args.text:
        from .voice.listen import Listener

        print(f"{DIM}Loading speech model ({settings.whisper_model})...{RESET}")
        listener = Listener(settings.whisper_model, device=settings.whisper_device, hotwords=settings.wake_word.upper())

    print(f"{CYAN}LOKI online.{RESET} Brain: {describe_brain(settings)}. Say or type 'goodbye' to exit.")
    if settings.brain != "ollama":
        print(f"{YELLOW}Cloud brain: what you say, and any files, pages or emails LOKI reads, are sent to "
              f"{'Anthropic' if settings.brain == 'claude' else 'OpenAI'}.{RESET}")
    if args.wake:
        print(f"{DIM}Hands-free mode: say 'Hey {settings.wake_word.upper()}'. Ctrl+C to quit.{RESET}")
    print()
    if not args.quiet:
        speaker.say("LOKI online.")

    while True:
        try:
            if args.wake:
                user_text = wake_turn(listener, speaker)
            elif listener:
                typed = input(f"{DIM}[press Enter and speak, or type a message]{RESET} ")
                if typed.strip():
                    user_text = typed
                else:
                    print(f"{DIM}listening...{RESET}")
                    try:
                        user_text = listener.listen()
                    except Exception as e:  # mic glitches shouldn't kill LOKI
                        print(f"{YELLOW}Microphone error ({e}). Type your message instead.{RESET}")
                        user_text = input("you: ")
                    else:
                        print(f"you: {user_text}")
            else:
                user_text = input("you: ")
        except (EOFError, KeyboardInterrupt):
            break

        if not user_text.strip():
            continue
        if user_text.strip().lower().rstrip(".!") in EXIT_WORDS:
            break

        print(f"{DIM}  thinking...{RESET}", flush=True)
        started = time.perf_counter()
        try:
            answer = agent.ask(user_text)
        except KeyboardInterrupt:  # Ctrl+C cancels this request, not LOKI
            print(f"{YELLOW}  (cancelled){RESET}\n")
            continue
        except Exception as e:  # e.g. Ollama not running or timed out
            answer = f"I couldn't reach my brain ({type(e).__name__}: {e}). Is Ollama running?"
        print(f"{CYAN}loki:{RESET} {answer} {DIM}({time.perf_counter() - started:.1f}s){RESET}\n")
        if not args.quiet:
            speaker.say(answer)

    if listener:
        listener.close()
    print("LOKI offline.")
    if not args.quiet:
        speaker.say("Goodbye.")


if __name__ == "__main__":
    main()
