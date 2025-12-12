import os
from datetime import datetime
REPORT_DIR = 'reports'

def list_reports(limit=100):
    if not os.path.exists(REPORT_DIR):
        return []
    files = sorted(os.listdir(REPORT_DIR), reverse=True)
    return files[:limit]

def stats():
    files = list_reports()
    return {
        "total_reports": len(files),
        "latest": files[0] if files else None,
        "generated_at": datetime.now().isoformat()
    }
