import os
import uvicorn
if __name__=="__main__":
    uvicorn.run("retinq_browser.app:app",host=os.getenv("RETINQ_HOST","127.0.0.1"),
                port=int(os.getenv("PORT","8512")),workers=1,access_log=False)
