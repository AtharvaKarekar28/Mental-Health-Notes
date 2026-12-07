"""Create and manage therapist/team accounts for the app. There is no public sign-up on purpose.

  python scripts/manage_users.py add  --username drsmith --name "Dr. Smith"
  python scripts/manage_users.py reset --username drsmith
  python scripts/manage_users.py list
"""
import argparse
import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import store  # noqa: E402


def ask_password() -> str:
    pw = getpass.getpass("Password (min 8 chars): ")
    if pw != getpass.getpass("Repeat password: "):
        sys.exit("Passwords don't match")
    return pw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["add", "reset", "list"])
    ap.add_argument("--username")
    ap.add_argument("--name", default="")
    a = ap.parse_args()
    if a.action == "list":
        for u in store.list_users():
            print(f"{u['id']:>3}  {u['username']:<20} {u['display_name']:<25} {u['created_at']}")
        return
    if not a.username:
        sys.exit("--username is required")
    try:
        if a.action == "add":
            uid = store.create_user(a.username, a.name or a.username, ask_password())
            print(f"Created user '{a.username}' (id {uid})")
        else:
            store.set_password(a.username, ask_password())
            print(f"Password updated for '{a.username}'")
    except Exception as e:
        sys.exit(f"Error: {e}")


if __name__ == "__main__":
    main()
