"""Help a worker correct a *rejected* native call. Never change or submit arguments.

Used by the shared native Team._error for all arms,
including experience-only and no-memory controls. Not an instruction appended
to the normal model prompt, a memory component, or an automatic retry.
"""
import json


def protocol_error_message(role, call, error):
    if error != "remaining must be a string" or role not in ("analyst","executor","verifier"):
        return error
    if not isinstance(call,dict) or not isinstance(call.get("function"),dict):
        return error
    f=call["function"]
    if f.get("name")!="submit_report" or not isinstance(f.get("arguments"),str):
        return error
    try:
        args=json.loads(f["arguments"])
    except (ValueError,RecursionError):
        return error
    if not isinstance(args,dict) or "remaining" not in args or isinstance(args["remaining"],str):
        return error
    kind={int:"integer",float:"number",type(None):"null",list:"array",dict:"object",bool:"boolean"}
    typ=kind.get(type(args["remaining"]))
    if typ is None:
        return error
    return (f"{error}. Native submit_report rejected: remaining received JSON {typ}; "
            'it describes work in words, not a count. If nothing is unresolved in YOUR current '
            'assignment, use the JSON string "None". Otherwise describe the unresolved work '
            'in a string. Distinguish any later team work from this assignment; this field is '
            'not the final task answer. No report was accepted. Submit one complete corrected '
            'submit_report call when ready.')
