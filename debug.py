import inspect
from mjlab.viewer import ViserPlayViewer

print(inspect.signature(ViserPlayViewer.__init__))
print([m for m in dir(ViserPlayViewer) if not m.startswith("_")])