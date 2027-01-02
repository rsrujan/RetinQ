"""Switch the entry point only after local verification. Never commits or pushes."""
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
path=root/'retinq_web/__main__.py'
old=b'"retinq_web.app:app"'
new=b'"retinq_browser.app:app"'
if sys.argv[1:]==['--undo']:
    old,new=new,old
elif sys.argv[1:]:
    sys.exit('Use no arguments or --undo')
else:
    sys.path.insert(0,str(root))
    from retinq_browser.app import app
data=path.read_bytes()
if data.count(old)!=1:sys.exit('No changes. Check retinq_web/__main__.py')
path.write_bytes(data.replace(old,new))
print('Updated only the application import in retinq_web/__main__.py')
