# Supervised tokens (MF-003a)

Text inside ⟦ ⟧ receives loss. Everything else is context.

## train-1 — 21 of 71 tokens supervised

```text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 26 Jul 2024

<|eot_id|><|start_header_id|>user<|end_header_id|>

Order 1031 shipped to Accra never arrived. Please log it.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

⟦{"order": 1031, "city": "Accra", "issue": "missing"}<|eot_id|>⟧
```

## train-3 — 43 of 115 tokens supervised

```text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Cutting Knowledge Date: December 2023
Today Date: 26 Jul 2024

<|eot_id|><|start_header_id|>user<|end_header_id|>

Order 5093 shipped to Quito is running late. Please log it.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

⟦{"order": 5093, "city": "Quito", "issue": "late"}<|eot_id|>⟧<|start_header_id|>user<|end_header_id|>

Also order 4103 to Prague contained the wrong item.<|eot_id|><|start_header_id|>assistant<|end_header_id|>

⟦{"order": 4103, "city": "Prague", "issue": "wrong_item"}<|eot_id|>⟧
```

## train-4 — 30 of 248 tokens supervised

```text
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

Environment: ipython
Cutting Knowledge Date: December 2023
Today Date: 26 Jul 2024

<|eot_id|><|start_header_id|>user<|end_header_id|>

Given the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.

Respond in the format {"name": function name, "parameters": dictionary of argument name and its value}.Do not use variables.

{
    "type": "function",
    "function": {
        "name": "lookup_order",
        "description": "Look up the shipping status of an order",
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "integer",
                    "description": "Order number"
                }
            },
            "required": [
                "order_id"
            ]
        }
    }
}

Where is order 4387?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

⟦{"name": "lookup_order", "parameters": {"order_id": 4387}}<|eot_id|>⟧<|start_header_id|>ipython<|end_header_id|>

"{\"status\": \"in transit\", \"city\": \"Kyoto\"}"<|eot_id|><|start_header_id|>assistant<|end_header_id|>

⟦Order 4387 is in transit in Kyoto.<|eot_id|>⟧
```
