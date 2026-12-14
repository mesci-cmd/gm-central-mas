"""Bounded public evidence views; references always retain the full original."""
import ast
import copy


def evidence_view(record):
    view = {key: copy.deepcopy(value) for key, value in record.items() if key != "code"}
    view["code"] = record["code"][:2000]
    view["code_truncated"] = len(record["code"]) > 2000
    output = view["actual_output"]
    end = min(len(output["text"]), 1500)
    output["text"] = output["text"][:end]
    output["next_offset"] = end if end < output["total_chars"] else None
    output["truncated"] = output["next_offset"] is not None
    return view


def evidence_index(records):
    result = []
    for row in records:
        api_calls = []
        try:
            tree = ast.parse(row["code"])
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                name = ast.unparse(node.func)
                if name.startswith("apis.") and name not in api_calls:
                    api_calls.append(name)
        except SyntaxError:
            pass  # Descriptive metadata only: never repair or execute model code.
        result.append({"history_index": row["history_index"], "actor": row["actor"],
                       "origin": row["origin"], "api_calls": api_calls,
                       "code_preview": row["code"][:350],
                       "code_preview_truncated": len(row["code"]) > 350,
                       "record_result_id": row["record_result_id"],
                       "output_result_id": row["actual_output"]["result_id"]})
    return result


def report_view(role, value, reference):
    return {"source_role": role, "kind": "unverified_worker_report",
            "fields": {key: text[:1000] for key, text in value.items()},
            "truncated_fields": [key for key, text in value.items() if len(text) > 1000],
            "full_report_result_id": reference["result_id"]}
