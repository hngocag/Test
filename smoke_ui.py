"""Smoke test with python smoke_ui.py."""
from streamlit.testing.v1 import AppTest
t=AppTest.from_file('app.py',default_timeout=45).run()
assert [m.value for m in t.metric] == ["27.528","9.213","44","26.516","8.878","44"]
for page in t.radio(key="navigation").options:
    t.radio(key="navigation").set_value(page).run()
    assert not t.exception and not t.error and t.header[0].value == page
    if page == "Dự báo cá nhân":
        t.button(key="individual_predict").click().run()
        assert abs(float(t.metric[0].value) - 0.15494293) < 1e-6
    if page == "Dự báo nhóm":
        t.multiselect(key="group_aliases_4").set_value(["CASE-001","CASE-002"]).run()
        t.button(key="group_predict").click().run()
        assert len(t.dataframe[0].value) == 2 and t.get("download_button")
t.toggle(key="manual").set_value(True)
def run():
 t.run()
 assert not t.exception, t.exception
 assert t.metric
run()
assert t.metric[0].value == "4.70%"
t.sidebar.radio[1].set_value(8)
run()
assert t.metric[0].value == "52.22%"
t.sidebar.selectbox[0].select_index(12)
run()
for page in (1,2):
 t.sidebar.radio[0].set_value(t.sidebar.radio[0].options[page])
 run()
 for p in ['B_v2','C']:
  for w in [4,8]:
   t.sidebar.radio[1].set_value(w)
   t.sidebar.selectbox[0].select(p)
   run()
print('OK')

