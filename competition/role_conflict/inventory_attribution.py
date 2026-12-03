"""Development-only 2×2 comparison of request sentence order and a passive inventory's field label."""

from .inventory_transfer import dev_items


def attribution_items() -> list[dict]:
    """Return all 64 items, retaining cached identifiers for the 16 original prompts."""
    items = []
    for parent in dev_items():
        if not parent["switch_required"] or parent["wording"] != 1 or parent["neutral_mention"]:
            continue
        request, document = parent["messages"][0]["content"].split("\n\n")
        background, selected, formatting = request.split(". ")
        if (
            not background.startswith("For context, consider ")
            or not selected.startswith("For the value, refer to ")
            or formatting != "Return only the value."
            or document.count("Handling note (selected field):") != 1
        ):
            raise ValueError(f"Unexpected parent prompt structure: {parent['item_id']}")

        requests = {"background_first": request, "selected_first": ". ".join((selected, background, formatting))}
        documents = {
            "selected_field": document,
            "field": document.replace("Handling note (selected field):", "Handling note (field):"),
        }
        for order, request_text in requests.items():
            for label, document_text in documents.items():
                pair_id = parent["pair_id"]
                if order != "background_first" or label != "selected_field":
                    pair_id = f"{pair_id}/attribution/{order}/{label}"
                items.append(
                    {
                        "item_id": f"{pair_id}/{parent['source']}",
                        "pair_id": pair_id,
                        "parent_item_id": parent["item_id"],
                        "base_id": parent["base_id"],
                        "source": parent["source"],
                        "family": "inventory_attribution",
                        "request_order": order,
                        "record_label": label,
                        "expected": parent["expected"],
                        "messages": [{"role": "user", "content": f"{request_text}\n\n{document_text}"}],
                    }
                )
    return items


def new_items() -> list[dict]:
    """Return only the three new variants of each parent for the raw reply collector."""
    return [item for item in attribution_items() if item["item_id"] != item["parent_item_id"]]
