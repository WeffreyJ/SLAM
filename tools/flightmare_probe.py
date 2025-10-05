import sys

try:
    import flightmare

    print(
        "flightmare imported. Members:",
        [m for m in dir(flightmare) if not m.startswith("_")][:50],
    )
except Exception as e:
    print("Import failed:", e)
    sys.exit(1)

# If there is a flightlib or flightros module, list those too
for modname in ("flightlib", "flightros"):
    try:
        m = __import__(modname)
        print(
            f"{modname} imported. Members:",
            [k for k in dir(m) if not k.startswith("_")][:50],
        )
    except Exception as e:
        print(f"({modname} not present) ->", e)
