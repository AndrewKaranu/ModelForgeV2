from _fake import imported, plan

imported("datasets")


class Dataset(list):
    @classmethod
    def from_list(cls, rows):
        if plan("packed"):
            rows = [{name: [value for row in rows for value in row[name]] for name in rows[0]}]
        if plan("all_tokens"):
            rows = [{**row, "labels": row["input_ids"]} for row in rows]
        return cls(rows)
