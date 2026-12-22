"""Manages the users who can log in. They are made here and not through the API, so nobody can sign themselves up.

    uv run python -m chatbot.users create alice            # asks for the password
    uv run python -m chatbot.users set-password alice      # also lifts a lockout
    uv run python -m chatbot.users delete alice            # their saved conversations stay
    uv run python -m chatbot.users list

In Docker Compose: docker compose exec api python -m chatbot.users create alice
Add --password-stdin to read the password from standard input, for scripts.
"""
import argparse
import getpass
import re
import sys

from .auth import hash_password, validate_new_password
from .relational_database import RelationalDatabase

USERNAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._@-]{0,63}")


def read_password(from_stdin):
    if from_stdin:
        password = sys.stdin.readline().rstrip("\r\n")
    else:
        password = getpass.getpass("Password: ")
        if password != getpass.getpass("Password again: "):
            raise SystemExit("The passwords differ")
    try:
        validate_new_password(password)
    except ValueError as error:
        raise SystemExit(str(error))
    return password


def main(argv=None):
    parser = argparse.ArgumentParser(prog="chatbot.users", description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("create", "set-password", "delete"):
        command = commands.add_parser(name)
        command.add_argument("username")
        if name != "delete":
            command.add_argument("--password-stdin", action="store_true")
    commands.add_parser("list")
    args = parser.parse_args(argv)

    if args.command in ("create", "set-password") and not USERNAME_PATTERN.fullmatch(args.username):
        raise SystemExit("A username is 1 to 64 letters, digits, dots, dashes, underscores or @, starting with a "
                         "letter or digit")
    database = RelationalDatabase.get_instance()
    if args.command == "create":
        if database.get_user(args.username):
            raise SystemExit("%s already exists. To change the password: set-password" % args.username)
        database.create_user(args.username, hash_password(read_password(args.password_stdin)))
        print("Created", args.username)
    elif args.command == "set-password":
        if not database.set_user_password(args.username, hash_password(read_password(args.password_stdin))):
            raise SystemExit("No user %s" % args.username)
        print("Changed the password of", args.username)
    elif args.command == "delete":
        if not database.delete_user(args.username):
            raise SystemExit("No user %s" % args.username)
        print("Deleted", args.username, "(a token they already have works until it expires)")
    else:
        for username, locked_until in database.list_users():
            print(username + ("  (locked until %s)" % locked_until if locked_until else ""))


if __name__ == "__main__":
    main()
