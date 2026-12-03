import importlib.util
for x in ['numpy','sklearn','matplotlib','nbformat','nbclient','reportlab']:
 print(x, bool(importlib.util.find_spec(x)))
