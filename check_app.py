"""End-to-end app test: switch scanning on for each sample source and check alerts appear."""
from streamlit.testing.v1 import AppTest

for source, models in [("Sample photos (thermal)", ["thermal"]),
                       ("Sample photos (colour)", ["people", "body"])]:
    at = AppTest.from_file("app.py", default_timeout=600).run()
    at.sidebar.radio[0].set_value(source).run()
    at.sidebar.multiselect[0].set_value(models).run()
    at.sidebar.toggle[0].set_value(True).run()
    errors = [e.value for e in at.exception] + [e.value for e in at.error]
    book = at.session_state["book"]
    alerts = book.confirmed()
    levels = {lvl: sum(a.level == lvl for a in alerts) for lvl in ("RED", "ORANGE", "YELLOW")}
    print(f"{source}: errors={errors} confirmed={len(alerts)} {levels} "
          f"tables={len(at.dataframe)} success={[s.value[:40] for s in at.success]}")
