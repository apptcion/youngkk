import json
import sys


def call_node(value):
    print(json.dumps({"type": "callback", "value": value}), flush=True)
    line = sys.stdin.readline()
    if not line:
        raise RuntimeError("Node closed stdin before replying to the callback")

    reply = json.loads(line)
    if "error" in reply:
        raise RuntimeError(f"Node callback failed: {reply['error']}")
    return reply["value"]


def main():
    request = json.loads(sys.stdin.readline())
    total = sum(request["values"])
    doubled = call_node(total)
    print(json.dumps({"type": "result", "value": doubled + 1}), flush=True)


if __name__ == "__main__":
    main()
