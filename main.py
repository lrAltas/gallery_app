#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FastAPI 图片画廊应用（动态根路径 + 目录树版本）

API 端点：
  GET  /api/config              → {"root_path": "..."|null}
  POST /api/config              → 保存 root_path 到 config.json
  GET  /api/browse?path=        → 列出目录内容（文件夹 + 图片）
  GET  /api/thumbnail?path=     → 返回缩略图（自动生成并缓存）
  GET  /api/image/{path:path}   → 返回原图
  POST /api/save                → 保存编辑后的图片到 edited/
"""
import os
import re
import logging
import asyncio
import base64
import json
from typing import List, Optional

from fastapi import FastAPI, Request, HTTPException, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from PIL import Image, UnidentifiedImageError
import aiofiles

# ---------------------------------------------------------------------------
# 基础配置
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")
THUMBS_DIR = os.path.join(BASE_DIR, "thumbnails")
EDITED_DIR = os.path.join(BASE_DIR, "edited")
STATIC_DIR = os.path.join(BASE_DIR, "static")

THUMB_MAX_SIZE = (400, 400)
MAX_BODY_SIZE = 50 * 1024 * 1024  # 50 MB
ALLOWED_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.gif'}

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# 确保必要目录存在
for d in (THUMBS_DIR, EDITED_DIR, STATIC_DIR):
    try:
        os.makedirs(d, exist_ok=True)
    except Exception as e:
        logger.exception("无法创建目录 %s: %s", d, e)

# ---------------------------------------------------------------------------
# 配置读写（config.json）
# ---------------------------------------------------------------------------
def _load_config() -> dict:
    """读取 config.json，不存在则返回默认值。"""
    if os.path.isfile(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.exception("读取 config.json 失败: %s", e)
    # 默认：root_path 未配置，saved_root_path 使用项目下的 edited 目录
    return {"root_path": None, "saved_root_path": EDITED_DIR}


def _save_config(cfg: dict) -> bool:
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
        return True
    except Exception as e:
        logger.exception("写入 config.json 失败: %s", e)
        return False


# 全局状态
_config = _load_config()
ROOT_PATH = _config.get("root_path")  # None 表示未配置

def _resolve_saved_root() -> str:
    """解析并确保 SAVED_ROOT_PATH 有效。"""
    srp = _config.get("saved_root_path") or EDITED_DIR
    if not os.path.isabs(srp):
        srp = os.path.abspath(os.path.join(BASE_DIR, srp))
    try:
        os.makedirs(srp, exist_ok=True)
    except Exception:
        srp = EDITED_DIR
        os.makedirs(srp, exist_ok=True)
    return srp

SAVED_ROOT_PATH = _resolve_saved_root()

# 确保静态挂载 edited 目录（回退兼容）
try:
    os.makedirs(EDITED_DIR, exist_ok=True)
except Exception:
    pass

# ---------------------------------------------------------------------------
# 路径安全工具
# ---------------------------------------------------------------------------
def _safe_resolve(root: str, rel: str) -> str:
    """将 rel 解析到 root 内的绝对路径；若穿越则抛出 403。"""
    if root is None:
        raise HTTPException(status_code=400, detail="root_path 未配置")

    # 规范化：移除开头的 /
    rel = rel.lstrip("/")
    # 拒绝包含 .. 的路径
    if ".." in rel.split("/") or ".." in rel.split("\\"):
        raise HTTPException(status_code=403, detail="路径包含非法字符")

    full = os.path.normpath(os.path.join(root, rel))
    real_root = os.path.realpath(root)
    real_full = os.path.realpath(full)
    if os.path.commonpath([real_root, real_full]) != real_root:
        raise HTTPException(status_code=403, detail="路径越权访问")
    return full


# ---------------------------------------------------------------------------
# 应用 & 中间件
# ---------------------------------------------------------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def _limit_body_size(request: Request, call_next):
    cl = request.headers.get("content-length")
    if cl:
        try:
            if int(cl) > MAX_BODY_SIZE:
                return JSONResponse({"detail": "Request body too large"}, status_code=413)
        except ValueError:
            pass
    return await call_next(request)


# 静态文件挂载（/static 和 /edited）
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/edited", StaticFiles(directory=EDITED_DIR), name="edited")

# ---------------------------------------------------------------------------
# 缩略图工具
# ---------------------------------------------------------------------------
def _gen_thumb_sync(src: str, dst: str) -> bool:
    try:
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.thumbnail(THUMB_MAX_SIZE, Image.LANCZOS)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            im.save(dst, format="JPEG", quality=85)
        return True
    except UnidentifiedImageError:
        logger.warning("无法识别的图片：%s", src)
        return False
    except Exception as e:
        logger.exception("缩略图生成失败 %s: %s", src, e)
        return False


async def _gen_thumb(src: str, dst: str) -> bool:
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, _gen_thumb_sync, src, dst)


def _thumb_cache_path(rel: str) -> str:
    """给定 root_path 下的相对路径 rel，返回 thumbnails/ 下对应的缓存路径。"""
    # 例如 rel = "sub/dir/photo.png" → thumbnails/sub/dir/photo.jpg
    base = os.path.splitext(rel)[0] + ".jpg"
    return os.path.join(THUMBS_DIR, base.lstrip("/"))


# ---------------------------------------------------------------------------
# API：配置
# ---------------------------------------------------------------------------
@app.get("/api/config")
async def api_get_config():
    return JSONResponse({
        "root_path": ROOT_PATH,
        "saved_root_path": SAVED_ROOT_PATH,
    })


@app.post("/api/config")
async def api_post_config(request: Request):
    global ROOT_PATH, SAVED_ROOT_PATH
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="无法解析请求体")

    # ---- root_path ----
    rp = body.get("root_path")
    if rp is not None and (not isinstance(rp, str) or not rp.strip()):
        raise HTTPException(status_code=400, detail="root_path 不能为空字符串")
    if rp is not None:
        if not os.path.isabs(rp):
            rp = os.path.abspath(os.path.join(BASE_DIR, rp))
        if not os.path.isdir(rp):
            try:
                os.makedirs(rp, exist_ok=True)
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"无法创建目录: {e}")

    # ---- saved_root_path ----
    srp = body.get("saved_root_path")
    if srp is not None and (not isinstance(srp, str) or not srp.strip()):
        srp = EDITED_DIR  # 空则回退默认
    if srp is not None:
        if not os.path.isabs(srp):
            srp = os.path.abspath(os.path.join(BASE_DIR, srp))
        if not os.path.isdir(srp):
            try:
                os.makedirs(srp, exist_ok=True)
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"无法创建保存目录: {e}")

    # ---- 强制规则：两者不能相同 ----
    if rp is not None and srp is not None:
        if os.path.realpath(rp) == os.path.realpath(srp):
            raise HTTPException(status_code=400, detail="保存路径不能与图片根路径相同，请更换")

    # ---- 持久化 ----
    if rp is not None:
        ROOT_PATH = rp
        _config["root_path"] = rp
    if srp is not None:
        SAVED_ROOT_PATH = srp
        _config["saved_root_path"] = srp

    if not _save_config(_config):
        raise HTTPException(status_code=500, detail="写入 config.json 失败")

    logger.info("配置已更新: root_path=%s, saved_root_path=%s", ROOT_PATH, SAVED_ROOT_PATH)
    return JSONResponse({
        "root_path": ROOT_PATH,
        "saved_root_path": SAVED_ROOT_PATH,
    })


# ---------------------------------------------------------------------------
# API：目录浏览
# ---------------------------------------------------------------------------
@app.get("/api/browse")
async def api_browse(path: str = Query("", description="root_path 下的相对路径")):
    if ROOT_PATH is None:
        return JSONResponse([], status_code=200)

    abs_dir = _safe_resolve(ROOT_PATH, path)
    if not os.path.isdir(abs_dir):
        raise HTTPException(status_code=404, detail="目录不存在")

    entries: List[dict] = []
    try:
        names = sorted(os.listdir(abs_dir))
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"读取目录失败: {e}")

    dirs: List[dict] = []
    files: List[dict] = []

    for name in names:
        full = os.path.join(abs_dir, name)
        # 构造相对路径
        rel = os.path.join(path, name).replace("\\", "/")

        if os.path.isdir(full):
            dirs.append({
                "name": name,
                "type": "directory",
                "path": rel,
            })
        elif os.path.isfile(full):
            ext = os.path.splitext(name)[1].lower()
            if ext not in ALLOWED_EXTS:
                continue
            files.append({
                "name": name,
                "type": "file",
                "path": rel,
                "thumbnail_url": f"/api/thumbnail?path={rel}",
            })

    # 目录在前，文件在后
    entries = dirs + files
    return JSONResponse(entries)


# ---------------------------------------------------------------------------
# API：缩略图
# ---------------------------------------------------------------------------
@app.get("/api/thumbnail")
async def api_thumbnail(path: str = Query(..., description="root_path 下的相对路径")):
    if ROOT_PATH is None:
        raise HTTPException(status_code=400, detail="root_path 未配置")

    src = _safe_resolve(ROOT_PATH, path)
    if not os.path.isfile(src):
        raise HTTPException(status_code=404, detail="图片不存在")

    cache = _thumb_cache_path(path)

    # 若缓存不存在或过期（源文件更新），则重新生成
    need_gen = True
    if os.path.isfile(cache):
        try:
            need_gen = os.path.getmtime(src) > os.path.getmtime(cache)
        except Exception:
            need_gen = True

    if need_gen:
        ok = await _gen_thumb(src, cache)
        if not ok:
            raise HTTPException(status_code=500, detail="缩略图生成失败")

    return FileResponse(cache, media_type="image/jpeg")


# ---------------------------------------------------------------------------
# API：原图
# ---------------------------------------------------------------------------
@app.get("/api/image/{path:path}")
async def api_image(path: str):
    if ROOT_PATH is None:
        raise HTTPException(status_code=400, detail="root_path 未配置")

    src = _safe_resolve(ROOT_PATH, path)
    if not os.path.isfile(src):
        raise HTTPException(status_code=404, detail="图片不存在")

    # 根据扩展名设置 MIME 类型
    ext = os.path.splitext(path)[1].lower()
    mime_map = {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
        ".gif": "image/gif",
    }
    return FileResponse(src, media_type=mime_map.get(ext, "application/octet-stream"))


# ---------------------------------------------------------------------------
# API：保存编辑后的图片
# ---------------------------------------------------------------------------
@app.post("/api/save")
async def api_save_image(request: Request):
    """保存编辑后的图片到 SAVED_ROOT_PATH/relative_path，自动去重，返回绝对路径。"""
    # 第一步：解析请求体
    try:
        payload = await request.json()
    except Exception:
        logger.warning("[保存] 无法解析请求体")
        raise HTTPException(status_code=400, detail="无法解析请求体（请发送 JSON）")

    image_data = payload.get("image_data")
    relative_path = payload.get("relative_path") or payload.get("filename")
    logger.info("[保存] 请求参数: relative_path=%s, image_data_len=%s", relative_path, len(image_data or ""))
    print(f"[保存请求] relative_path: {relative_path}")
    print(f"[保存请求] saved_root_path 配置为: {SAVED_ROOT_PATH}")

    if not image_data or not relative_path:
        raise HTTPException(status_code=400, detail="缺少 image_data 或 relative_path 字段")

    # 第二步：检查 saved_root_path 是否已配置
    if not SAVED_ROOT_PATH or not os.path.isdir(SAVED_ROOT_PATH):
        logger.error("[保存] SAVED_ROOT_PATH 无效: %s", SAVED_ROOT_PATH)
        raise HTTPException(status_code=400, detail="保存路径未配置，请在画廊首页设置 saved_root_path")

    # 第三步：安全检查 — 路径穿越防护
    rel = relative_path.lstrip("/")
    if ".." in rel.split("/") or ".." in rel.split("\\"):
        logger.warning("[保存] 路径包含非法字符: %s", relative_path)
        raise HTTPException(status_code=400, detail="非法文件路径，包含 .. 穿越字符")

    # 拼接完整路径并验证在 saved_root_path 内
    abs_path = os.path.normpath(os.path.join(SAVED_ROOT_PATH, rel))
    real_saved = os.path.realpath(SAVED_ROOT_PATH)
    real_dest = os.path.realpath(abs_path)
    if os.path.commonpath([real_saved, real_dest]) != real_saved:
        logger.warning("[保存] 路径越权: saved=%s, dest=%s", real_saved, real_dest)
        raise HTTPException(status_code=400, detail="路径越权，目标不在保存目录内")

    logger.info("[保存] 目标路径: %s", abs_path)
    print(f"[保存请求] 完整目标路径: {abs_path}")

    # 第四步：处理 base64 数据
    if isinstance(image_data, str) and image_data.startswith("data:"):
        try:
            image_data = image_data.split(",", 1)[1]
        except Exception:
            pass

    try:
        binary = base64.b64decode(image_data)
    except Exception as e:
        logger.warning("[保存] base64 解码失败: %s", e)
        raise HTTPException(status_code=400, detail="无效的 base64 数据")

    logger.info("[保存] 解码后数据大小: %d bytes", len(binary))

    # 第五步：创建目录（递归）
    parent = os.path.dirname(abs_path)
    try:
        os.makedirs(parent, exist_ok=True)
        logger.info("[保存] 目录已就绪: %s", parent)
        print(f"[保存请求] 目录已就绪（或已存在）: {parent}")
    except Exception as e:
        logger.exception("[保存] 无法创建目录: %s", parent)
        print(f"[保存请求] ❌ 创建目录失败: {parent}, 异常: {e}")
        raise HTTPException(status_code=500, detail=f"无法创建目录: {e}")

    # 第六步：去重（文件已存在则追加 _(1), _(2) ...）
    base, ext = os.path.splitext(abs_path)
    counter = 1
    final_path = abs_path
    while os.path.exists(final_path):
        final_path = f"{base}_({counter}){ext}"
        counter += 1
    if final_path != abs_path:
        logger.info("[保存] 文件已存在，重命名为: %s", os.path.basename(final_path))

    # 第七步：写入文件
    try:
        async with aiofiles.open(final_path, "wb") as f:
            await f.write(binary)
        logger.info("[保存] ✅ 文件写入成功: %s (%d bytes)", final_path, len(binary))
        print(f"[保存请求] ✅ 文件写入成功: {final_path} ({len(binary)} bytes)")
    except Exception as e:
        logger.exception("[保存] ❌ 文件写入失败: %s", final_path)
        print(f"[保存请求] ❌ 文件写入失败: {final_path}, 异常: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"写入失败: {e}")

    # 第八步：返回结果
    return JSONResponse({
        "status": "success",
        "absolute_path": final_path,
        "relative_path": os.path.relpath(final_path, SAVED_ROOT_PATH),
    })


# ---------------------------------------------------------------------------
# 启动
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", "65530"))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=False)
