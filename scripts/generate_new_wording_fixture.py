"""Build the independently worded MF-008a order-support suite for Messages JSONL import."""

import argparse
import json
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "runtimes/unsloth/fixtures/mf008a-new-wording.messages.jsonl"

LOOKUP_TOOLS = [{"type": "function", "function": {
    "name": "lookup_order",
    "description": "Look up the shipping status of an order",
    "parameters": {
        "type": "object",
        "properties": {"order_id": {"type": "integer", "description": "Order number"}},
        "required": ["order_id"],
    },
}}]

EXTRACTIONS = (
    ("The Lisbon customer opened parcel #{order} and found the contents cracked.", "Lisbon", "damaged"),
    ("There is still no package at the Oslo address. The missing shipment is #{order}.", "Oslo", "missing"),
    ("The promised window for #{order} has slipped. Destination on the label is Nairobi.", "Nairobi", "late"),
    ("Toronto buyer reports a kettle in the box instead of the shoes on invoice #{order}.", "Toronto", "wrong_item"),
    ("A crushed box turned up in Kyoto under reference #{order}. Everything inside was bent.", "Kyoto", "damaged"),
    ("The Lima branch checked receiving twice and has no trace of consignment #{order}.", "Lima", "missing"),
    ("It was due in Accra this morning. The carrier pushed delivery of #{order} to next week.", "Accra", "late"),
    ("For Prague reference #{order}, the packing slip says gloves but the box has socks.", "Prague", "wrong_item"),
    ("Complaint from Perth about #{order}: the frame was snapped when they unwrapped it.", "Perth", "damaged"),
    ("Quito says nothing was dropped off for receipt #{order}, even after a search at the address.", "Quito", "missing"),
    ("The revised ETA for shipment #{order} into Lisbon is after the original delivery deadline.", "Lisbon", "late"),
    ("The Nairobi depot got blue mugs under #{order}. They had paid for white plates.", "Nairobi", "wrong_item"),
)

LOOKUPS = (
    "Pull the latest tracking scan for reference #{order}.",
    "Has package #{order} made it past the sorting center yet?",
    "The tracking page won't load for me. Check the live status on #{order}.",
    "I'd like an update on the shipment listed under receipt #{order}.",
    "Can you see whether the carrier has dropped off #{order}?",
    "My dispatch ticket reads #{order}. Could you query the carrier for me?",
    "See what the shipping system says about purchase #{order} right now.",
    "Before I go to the pickup point, verify the whereabouts of parcel #{order}.",
    "Run a tracking check against #{order} and use the most recent event.",
    "The buyer is on the phone about #{order}. Find its current delivery stage.",
)

TRACKED = (
    ("Check receipt #{order} and tell me the stage and city in one sentence.", "in transit", "Kyoto"),
    ("Could you read back the shipping system's result for parcel #{order}?", "delivered", "Lima"),
    ("Please get a carrier update for purchase #{order} and include its location.", "held at customs", "Prague"),
    ("Use the tracking record to give dispatch a brief update on #{order}.", "delivered", "Accra"),
    ("Find the latest scan for #{order}, then summarize where the shipment stands.", "in transit", "Perth"),
    ("Give me a plain sentence with the shipping stage and location for ticket #{order}.", "held at customs", "Quito"),
)

NO_LOOKUP = (
    ("My receipt for #{order} already confirms delivery. Reply with only the word Delivered.", "Delivered"),
    ("Don't check the carrier for #{order}. I only need the reference number copied without the hash.", "{order}"),
    ("I'm drafting a note for shipment #{order}. Just return the phrase Tracking pending.", "Tracking pending"),
    ("Please acknowledge that you received reference #{order}. Say only Reference received.", "Reference received"),
)


def message(role: str, content: str) -> dict:
    return {"role": role, "content": content}


def lookup(order: int) -> dict:
    return {"role": "assistant", "tool_calls": [{
        "id": f"call_{order}", "type": "function",
        "function": {"name": "lookup_order", "arguments": json.dumps({"order_id": order})},
    }]}


def build_source() -> bytes:
    records = []
    for order, (prompt, city, issue) in enumerate(EXTRACTIONS, 81001):
        records.append({"messages": [
            message("system", "Record each complaint as JSON with the numeric order, city, and issue. "
                    "Use one issue code: damaged, missing, late, or wrong_item."),
            message("user", prompt.format(order=order)),
            message("assistant", json.dumps({"order": order, "city": city, "issue": issue})),
        ]})
    for order, prompt in enumerate(LOOKUPS, 81013):
        records.append({"messages": [message("user", prompt.format(order=order)), lookup(order)],
                        "tools": LOOKUP_TOOLS})
    for order, (prompt, status, city) in enumerate(TRACKED, 81023):
        records.append({"messages": [
            message("user", prompt.format(order=order)),
            lookup(order),
            {"role": "tool", "tool_call_id": f"call_{order}", "content": json.dumps({"status": status, "city": city})},
            message("assistant", f"Order {order} is {status} in {city}."),
        ], "tools": LOOKUP_TOOLS})
    for order, (prompt, answer) in enumerate(NO_LOOKUP, 81029):
        records.append({"messages": [message("user", prompt.format(order=order)),
                                     message("assistant", answer.format(order=order))], "tools": LOOKUP_TOOLS})
    return ("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n").encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the checked-in source matches the generator.")
    args = parser.parse_args()
    source = build_source()
    if args.check:
        if not SOURCE.is_file() or SOURCE.read_bytes() != source:
            raise SystemExit(f"{SOURCE.name} does not match the generator")
    else:
        SOURCE.write_bytes(source)


if __name__ == "__main__":
    main()
