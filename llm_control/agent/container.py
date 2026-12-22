"""컵·통의 치수를 top 영상에서 재고, 쥔 물건을 넣을 자세를 계산한다."""

import math

import numpy as np

PIXEL_SD = 3.0  # 모델이 찍는 점의 오차
ANGLES = np.linspace(0, 2 * math.pi, 73)[:-1]


def _circle(view, x, y, z, r):
    """수평 원을 영상에 투영한 점들."""
    p = view.P @ np.stack([x + r * np.cos(ANGLES), y + r * np.sin(ANGLES), np.full(72, z), np.ones(72)])
    return (p[:2] / p[2]).T


def measure(view, rim, base_bottom, base_ratio=0.85):
    """입구 윤곽의 영상 속 왼쪽·오른쪽·위·아래 끝(rim)과 밑변의 맨 아래 점에 맞는 원통형 치수를 구한다.

    바닥 중심이 입구 중심 바로 아래에 있다는 조건으로 높이가 정해진다. 바닥 폭은 점으로 찍기
    애매해 입구 폭에 대한 비율(base_ratio)로 받고, 그 불확실성을 높이 오차에 넣는다. 네모난 통은 같은 폭의 원으로 근사한다."""
    rim = np.array(rim, float)
    have = np.array([rim[0, 0], rim[1, 0], rim[2, 1], rim[3, 1], base_bottom[1]])

    def residual(p):
        x, y, h, r, taper = p
        c = _circle(view, x, y, view.table_z + h, r)
        b = _circle(view, x, y, view.table_z, r * taper)
        want = np.array([c[:, 0].min(), c[:, 0].max(), c[:, 1].min(), c[:, 1].max(), b[:, 1].max()])
        return np.append((want - have) / PIXEL_SD, (taper - base_ratio) / 0.1)

    best = None
    for h0 in (60.0, 100.0, 150.0):
        u, v = rim.mean(0)
        x, y = view.locate(u, v, h0)
        left, right = view.locate(*rim[0], h0), view.locate(*rim[1], h0)
        p = np.array([x, y, h0, max(10.0, math.dist(left, right) / 2), base_ratio])
        step = np.array([0.5, 0.5, 0.5, 0.5, 0.01])
        damp, r = 1e-2, residual(p)
        for _ in range(60):
            J = np.stack([(residual(p + np.eye(5)[i] * step[i]) - r) / step[i] for i in range(5)], 1)
            A = J.T @ J
            d = np.linalg.solve(A + damp * np.diag(np.diag(A) + 1e-9), -J.T @ r)
            q = p + d
            q[2], q[3], q[4] = np.clip(q[2], 5, 300), np.clip(q[3], 5, 200), np.clip(q[4], 0.3, 1.3)
            rq = residual(q)
            if rq @ rq < r @ r:
                done = np.abs(q - p).max() < 0.01
                p, r, damp = q, rq, damp / 3
                if done:
                    break
            else:
                damp *= 4
                if damp > 1e8:
                    break
        if best is None or r @ r < best[1] @ best[1]:
            best = (p, r, A)
    p, r, A = best
    sd = np.sqrt(np.diag(np.linalg.pinv(A)))
    return {"x": float(p[0]), "y": float(p[1]), "height": float(p[2]), "radius": float(p[3]), "taper": float(p[4]),
            "height_sd": float(math.hypot(sd[2], 4.0)), "misfit_px": float(np.abs(r[:-1]).max() * PIXEL_SD)}


# ---------------------------------------------------------------- 쥔 물건을 넣을 자세
RIM_GAP = 20.0  # 컵 위를 지날 때 물건 아래 끝과 입구 사이의 여유
RELEASE_GAP = 12.0  # 놓을 때 집게와 입구 사이
WALL = 4.0  # 입구 안쪽 반지름은 바깥보다 이만큼 작다고 본다


def held_points(T, grip):
    """집게 좌표의 두 끝을 로봇 좌표로 옮겨 (아래 끝, 위 끝)을 돌려준다."""
    return sorted(([T[i][3] * 1000 + sum(T[i][k] * p[k] for k in range(3)) for i in range(3)] for p in grip),
                  key=lambda p: p[2])


def _tilt(low, high):
    return math.degrees(math.atan2(math.dist(low[:2], high[:2]), high[2] - low[2]))


def insert_plan(kin, seed, box, table_z, cup, grip, thickness):
    """물건을 세워 컵 입구 위로 옮기는 자세(hover)와 놓는 자세(release)를 구한다. 안 되면 이유를 돌려준다."""
    top = table_z + cup["height"]
    clear = top + RIM_GAP + min(10.0, cup["height_sd"])

    def clamp(value, axis):
        return min(max(value, box[axis][0]), box[axis][1])

    def aim(z, pitch, x, y, q):
        """물건의 축이 입구 높이(물건이 더 위에 있으면 아래 끝)에서 컵 중심을 지나게 x, y를 맞춘다."""
        far = 0
        for _ in range(6):
            q, info = kin.ik({"x": x, "y": y, "z": z, "pitch": pitch, "roll": 0.0}, q)
            low, high = held_points(kin.fk_matrix(q), grip)
            t = min(1.0, max(0.0, (top - low[2]) / max(1.0, high[2] - low[2])))
            dx, dy = (cup[k] - low[i] - t * (high[i] - low[i]) for i, k in enumerate("xy"))
            nx, ny = clamp(x + dx, "x"), clamp(y + dy, "y")
            far += info["pos_err_mm"] > 2 or abs(info["pitch_err_deg"]) > 2
            if math.hypot(nx - x, ny - y) < 1.0 or far == 2:  # 닿지 않는 자세는 오래 풀지 않는다
                break
            x, y = nx, ny
        ok = info["pos_err_mm"] < 2 and abs(info["pitch_err_deg"]) < 2
        return x, y, q, low, high, math.hypot(dx, dy), ok

    def fit(low, high, off):
        """입구 안으로 들어간 깊이와 옆으로 남는 여유."""
        depth = top - low[2]
        lean = max(0.0, depth) * math.tan(math.radians(_tilt(low, high)))
        return depth, min(cup["radius"] - WALL, cup["radius"] * cup["taper"] - lean) - off - thickness / 2

    def best(z_for, lifts=(0,)):
        """닿을 수 있는 자세 가운데 물건이 가장 똑바로 서고 컵 중심에 가까운 것.
        z_for는 집게 아래로 나온 물건의 길이를 받아 집게 높이를 준다."""
        found = []
        for lift in lifts:
            x, y, q, below = cup["x"], cup["y"], seed, 60.0
            for pitch in (0, 5, 10, 15, 20, 25):
                for _ in range(2):  # 기울기에 따라 아래로 나온 길이가 달라지므로 다시 맞춘다
                    z = z_for(below) + lift
                    nx, ny, nq, low, high, off, ok = aim(z, pitch, x, y, q)
                    if not ok:
                        break
                    x, y, q, below = nx, ny, nq, z - low[2]
                if ok and off < 18:
                    pose = {"x": round(x), "y": round(y), "z": round(z), "pitch": pitch, "roll": 0}
                    cost = _tilt(low, high) + 0.05 * pitch + off
                    if lifts != (0,):  # 놓는 자세는 깊이와 옆 여유가 모두 되는 것을 먼저 고른다
                        depth, room = fit(low, high, off)
                        cost += 0.5 * max(0.0, 40 - depth) + (100 if depth < 20 else 0) + (100 if room < 3 else 0)
                    found.append((cost, pose, low, high, below, off))
        return min(found, key=lambda f: f[0]) if found else None

    ceiling = box["z"][1]
    hover = best(lambda below: min(ceiling, max(clear + below, table_z + 120)))
    if not hover:
        return {"ok": False, "reason": "컵 위로 팔이 닿지 않습니다. 컵이 너무 멀거나 가깝습니다."}
    below = hover[4]
    result = {"mm_below_grip": round(below)}
    if clear + below > ceiling + 1:
        return result | {"ok": False, "reason": f"아래로 가는 쪽이 {below:.0f} mm로 길어 컵 입구를 넘지 못합니다. "
                         f"잡는 곳을 아래로 갈 끝 쪽으로 {clear + below - ceiling + 5:.0f} mm 이상 옮겨 다시 잡으세요."}
    # 집게는 입구보다 조금 위에 남기고, 물건 끝은 바닥에 닿기 전까지 내린다. 낮은 곳에 팔이 닿지 않으면 조금 위에서 놓는다.
    release = best(lambda b: max(top + RELEASE_GAP, table_z + 8 + b), (0, 10, 20, 30))
    if not release:
        return result | {"ok": False, "reason": "놓을 높이까지 팔이 닿지 않습니다. 컵이 너무 멀거나 가깝습니다."}
    hover, (_, release, low2, high2, _, off) = hover[1], release
    tilt, (depth, room) = _tilt(low2, high2), fit(low2, high2, off)
    if depth < 20:
        return result | {"ok": False, "reason": f"물건 끝이 입구 안으로 {depth:.0f} mm밖에 들어가지 않습니다. "
                         "잡는 곳을 아래로 갈 끝에서 더 먼 쪽으로 옮겨 다시 잡으세요."}
    if room < 3:
        return result | {"ok": False, "reason": f"입구 폭 {2 * cup['radius']:.0f} mm에 비해 물건이 굵거나"
                         f"({thickness:.0f} mm) 많이 기울었습니다(수직에서 {tilt:.0f}°)."}
    return result | {"ok": True, "hover": hover, "release": release, "tilt_from_vertical": round(tilt),
                     "depth_mm": round(depth), "side_room_mm": round(room)}


def wall_hit(table_z, cup, low, high, thickness):
    """물건이 컵 벽이나 테두리와 겹치는 깊이(mm). 0이면 닿지 않는다."""
    top, worst = table_z + cup["height"] + 5.0, 0.0
    for t in np.linspace(0, 1, 12):
        x, y, z = (a + t * (b - a) for a, b in zip(low, high))
        if z >= top:
            continue
        d = math.hypot(x - cup["x"], y - cup["y"])
        inner, outer = max(12.0, cup["radius"] - thickness / 2), cup["radius"] + thickness / 2 + 3
        if inner < d < outer:
            worst = max(worst, min(d - inner, outer - d, top - z))
    return worst
