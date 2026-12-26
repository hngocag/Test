"""Smoke test with python smoke_ui.py."""
from streamlit.testing.v1 import AppTest
t=AppTest.from_file('app.py',default_timeout=45)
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

