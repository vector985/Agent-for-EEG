"""Patient navigation data that stays in the local conversation interface."""

from collections import defaultdict


def patient_catalog(records):
    by_patient = defaultdict(list)
    for record in records:
        if record.subject_id:
            by_patient[record.subject_id].append(record)

    rows = []
    for identifier, entries in by_patient.items():
        names = {record.patient_name for record in entries if record.patient_name}
        entries.sort(key=lambda row: row.acq_date or "", reverse=True)
        rows.append({
            "id": identifier,
            "name": next(iter(names)) if len(names) == 1 else None,
            "registered_id": None if identifier.startswith("sub-local-") else identifier,
            "name_conflict": len(names) > 1,
            "records": [
                {
                    "id": record.id,
                    "visit": record.session_id,
                    "date": record.acq_date,
                    "format": record.path.suffix[1:].upper(),
                    "condition": record.condition,
                }
                for record in entries
            ],
        })
    return sorted(rows, key=lambda row: ((row["name"] or row["registered_id"] or row["id"]).casefold(), row["id"]))
