# advanced_platformer.py
# Single-file 2D platformer with procedural levels, physics, A* enemy pathfinding,
# items, inventory, simple particle system, save/load, and pause/menu.
# Requires: pygame
# Run: python advanced_platformer.py

import pygame
import random
import math
import json
import heapq
from collections import deque, namedtuple

pygame.init()
WIDTH, HEIGHT = 960, 640
SCREEN = pygame.display.set_mode((WIDTH, HEIGHT))
CLOCK = pygame.time.Clock()
FONT = pygame.font.SysFont("Arial", 18)
TITLE = "Skyspace: Mini Chaos (demo)"
pygame.display.set_caption(TITLE)

TILE = 32
ROWS = HEIGHT // TILE
COLS = WIDTH // TILE

# Colors (kept simple)
BG = (18, 20, 28)
PLAYER_COLOR = (100, 200, 255)
ENEMY_COLOR = (255, 100, 120)
PLATFORM_COLOR = (80, 80, 90)
ITEM_COLOR = (255, 230, 120)
PARTICLE_COLOR = (255, 170, 50)
HUD_BG = (30, 30, 40, 200)

# Utilities
Vec = pygame.math.Vector2
SAVE_FILE = "savegame.json"

def clamp(x, a, b): return max(a, min(b, x))

# A* for grid pathfinding used by enemies
def astar(start, goal, grid, walkable=lambda v: True):
    # start, goal: (r,c)
    rows, cols = len(grid), len(grid[0])
    def neighbors(node):
        r, c = node
        for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
            nr, nc = r+dr, c+dc
            if 0 <= nr < rows and 0 <= nc < cols and walkable((nr,nc)):
                yield (nr,nc)
    def h(a,b):
        return abs(a[0]-b[0])+abs(a[1]-b[1])
    openq = []
    heapq.heappush(openq, (0+h(start,goal), 0, start, None))
    came = {}
    gscore = {start:0}
    while openq:
        f, g, node, parent = heapq.heappop(openq)
        if node in came: continue
        came[node] = parent
        if node == goal:
            # reconstruct
            path = []
            cur = node
            while cur:
                path.append(cur)
                cur = came[cur]
            path.reverse()
            return path
        for nb in neighbors(node):
            ng = g + 1
            if nb in gscore and ng >= gscore[nb]: continue
            gscore[nb] = ng
            heapq.heappush(openq, (ng + h(nb,goal), ng, nb, node))
    return None

# Procedural level generator (tile grid)
def generate_level(rows, cols, fill_prob=0.12, platform_rows=8):
    grid = [[0 for _ in range(cols)] for _ in range(rows)]
    # ground
    for c in range(cols):
        grid[rows-1][c] = 1
    # random floating platforms
    for r in range(rows-4, rows-4-platform_rows, -2):
        for c in range(2, cols-2):
            if random.random() < fill_prob:
                length = random.randint(2, 6)
                for k in range(length):
                    cc = clamp(c + k, 0, cols-1)
                    if random.random() < 0.85:
                        grid[r][cc] = 1
    # some pillars
    for _ in range(cols//5):
        c = random.randint(2, cols-3)
        height = random.randint(2, rows//3)
        for r in range(rows-1, rows-1-height, -1):
            grid[r][c] = 1
    # ensure a path from left to right by removing blocker columns
    for c in range(cols//4, 3*cols//4, cols//20):
        for r in range(rows-3):
            grid[r][c] = 0
    return grid

# Tilemap -> rectangles for collision
def tile_rects(grid):
    rects = []
    for r in range(len(grid)):
        for c in range(len(grid[0])):
            if grid[r][c]:
                rects.append(pygame.Rect(c*TILE, r*TILE, TILE, TILE))
    return rects

# Particle system (simple)
class Particle:
    def __init__(self, pos, vel, life, size):
        self.pos = Vec(pos)
        self.vel = Vec(vel)
        self.life = life
        self.size = size
    def update(self, dt):
        self.pos += self.vel * dt
        self.life -= dt
    def draw(self, surf):
        if self.life > 0:
            a = clamp(int(255 * (self.life / 1.2)), 0, 255)
            s = max(1, int(self.size * (self.life / 1.2)))
            pygame.draw.circle(surf, PARTICLE_COLOR, (int(self.pos.x), int(self.pos.y)), s)

# Entities
class Player:
    def __init__(self, x, y):
        self.pos = Vec(x,y)
        self.vel = Vec(0,0)
        self.w = 24; self.h = 30
        self.on_ground = False
        self.speed = 220
        self.jump_strength = 10.5
        self.health = 100
        self.max_health = 100
        self.inventory = {}
    @property
    def rect(self):
        return pygame.Rect(self.pos.x, self.pos.y, self.w, self.h)
    def apply_input(self, keys):
        ax = 0
        if keys[pygame.K_a] or keys[pygame.K_LEFT]: ax -= 1
        if keys[pygame.K_d] or keys[pygame.K_RIGHT]: ax += 1
        self.vel.x = ax * self.speed
    def jump(self):
        if self.on_ground:
            self.vel.y = -self.jump_strength * TILE
            self.on_ground = False
    def update(self, dt, tiles):
        # gravity
        self.vel.y += 30 * dt
        # apply velocity
        new_pos = Vec(self.pos) + self.vel * dt
        rect = pygame.Rect(new_pos.x, new_pos.y, self.w, self.h)
        # collision resolution (axis separated)
        # X axis
        rect_x = pygame.Rect(new_pos.x, self.pos.y, self.w, self.h)
        self.pos.x = new_pos.x
        for t in tiles:
            if rect_x.colliderect(t):
                if self.vel.x > 0:
                    self.pos.x = t.left - self.w - 0.001
                elif self.vel.x < 0:
                    self.pos.x = t.right + 0.001
                self.vel.x = 0
        # Y axis
        rect_y = pygame.Rect(self.pos.x, new_pos.y, self.w, self.h)
        self.pos.y = new_pos.y
        self.on_ground = False
        for t in tiles:
            if rect_y.colliderect(t):
                if self.vel.y > 0:
                    self.pos.y = t.top - self.h - 0.001
                    self.vel.y = 0
                    self.on_ground = True
                elif self.vel.y < 0:
                    self.pos.y = t.bottom + 0.001
                    self.vel.y = 0

    def draw(self, surf, cam):
        r = pygame.Rect(self.pos.x - cam.x, self.pos.y - cam.y, self.w, self.h)
        pygame.draw.rect(surf, PLAYER_COLOR, r)
        # simple health bar
        perc = self.health / self.max_health
        pygame.draw.rect(surf, (0,0,0), (10,10,140,16))
        pygame.draw.rect(surf, (200,30,30), (12,12, int(136*perc), 12))

class Enemy:
    def __init__(self, x, y, grid):
        self.pos = Vec(x,y)
        self.w = 24; self.h = 28
        self.speed = 90
        self.grid = grid
        self.path = None
        self.path_i = 0
        self.repath_cooldown = 0
        self.health = 40
    @property
    def rect(self):
        return pygame.Rect(self.pos.x, self.pos.y, self.w, self.h)
    def to_grid(self, v):
        # v: vector pos -> (r,c)
        return (int(v.y//TILE), int(v.x//TILE))
    def to_world(self, cell):
        r,c = cell
        return Vec(c*TILE + (TILE-self.w)/2, r*TILE + (TILE-self.h)/2)
    def update(self, dt, player, walkable_func):
        self.repath_cooldown -= dt
        if self.repath_cooldown <= 0:
            start = self.to_grid(self.pos)
            goal = self.to_grid(player.pos)
            path = astar(start, goal, self.grid, walkable=walkable_func)
            if path and len(path) > 1:
                self.path = path
                self.path_i = 1
            self.repath_cooldown = 0.4 + random.random()*0.6
        # follow path
        if self.path and self.path_i < len(self.path):
            target = self.to_world(self.path[self.path_i])
            dirv = (target - self.pos)
            if dirv.length() < 6:
                self.path_i += 1
            else:
                move = dirv.normalize()*self.speed*dt
                self.pos += move
        # face player? (not used visually)
    def draw(self, surf, cam):
        r = pygame.Rect(self.pos.x - cam.x, self.pos.y - cam.y, self.w, self.h)
        pygame.draw.rect(surf, ENEMY_COLOR, r)
        # small health
        perc = self.health / 40
        pygame.draw.rect(surf, (0,0,0), (r.x, r.y-6, self.w, 4))
        pygame.draw.rect(surf, (150,40,40), (r.x, r.y-6, int(self.w*perc), 4))

class Item:
    def __init__(self, x,y, kind):
        self.pos = Vec(x,y)
        self.w = 18; self.h = 18
        self.kind = kind
    @property
    def rect(self):
        return pygame.Rect(self.pos.x, self.pos.y, self.w, self.h)
    def draw(self, surf, cam):
        r = pygame.Rect(self.pos.x - cam.x, self.pos.y - cam.y, self.w, self.h)
        pygame.draw.rect(surf, ITEM_COLOR, r)
        txt = FONT.render(self.kind[0].upper(), True, (30,30,30))
        surf.blit(txt, (r.x+4, r.y+1))

# Camera
class Camera:
    def __init__(self, w, h):
        self.x = 0; self.y = 0
        self.w = w; self.h = h
    def follow(self, target):
        self.x = target.pos.x + target.w/2 - WIDTH/2
        self.y = target.pos.y + target.h/2 - HEIGHT/2
        # clamp world boundaries
        self.x = clamp(self.x, 0, self.w - WIDTH)
        self.y = clamp(self.y, 0, self.h - HEIGHT)

# Game class
class Game:
    def __init__(self):
        self.grid = generate_level(ROWS, COLS)
        self.tiles = tile_rects(self.grid)
        # create player near left
        self.player = Player(64, (ROWS-3)*TILE - 40)
        self.camera = Camera(COLS*TILE, ROWS*TILE)
        # enemies
        self.enemies = []
        self.items = []
        self.particles = []
        for i in range(6):
            x = random.randint(200, WIDTH-100)
            y = random.randint(0, HEIGHT-120)
            e = Enemy(x,y, self.grid)
            self.enemies.append(e)
        # scatter items
        kinds = ["potion", "coin", "speed"]
        for _ in range(8):
            c = random.randint(2, COLS-4)
            r = random.randint(2, ROWS-6)
            item = Item(c*TILE+6, r*TILE+6, random.choice(kinds))
            self.items.append(item)
        self.running = True
        self.paused = False
        self.show_help = False
        self.time = 0.0
        self.score = 0
        self.spawn_timer = 0
    def save(self):
        data = {
            "player": {"x": self.player.pos.x, "y": self.player.pos.y, "health": self.player.health, "inv": self.player.inventory},
            "score": self.score
        }
        with open(SAVE_FILE, "w") as f:
            json.dump(data, f)
        print("Saved game.")
    def load(self):
        try:
            with open(SAVE_FILE, "r") as f:
                data = json.load(f)
            p = data.get("player", {})
            self.player.pos.x = p.get("x", self.player.pos.x)
            self.player.pos.y = p.get("y", self.player.pos.y)
            self.player.health = p.get("health", self.player.health)
            self.player.inventory = p.get("inv", self.player.inventory)
            self.score = data.get("score", self.score)
            print("Loaded game.")
        except FileNotFoundError:
            print("No save found.")
    def spawn_enemy(self):
        x = random.randint(50, self.camera.w-50)
        y = random.randint(0, (ROWS-6)*TILE)
        self.enemies.append(Enemy(x,y,self.grid))
    def item_effect(self, item_kind):
        if item_kind == "potion":
            self.player.health = min(self.player.max_health, self.player.health + 30)
        elif item_kind == "coin":
            self.score += 10
        elif item_kind == "speed":
            self.player.speed += 30
            # revert after a while
            pygame.time.set_timer(pygame.USEREVENT+1, 6000)
    def update(self, dt, keys):
        if self.paused: return
        self.time += dt
        self.player.apply_input(keys)
        if (keys[pygame.K_SPACE] or keys[pygame.K_w] or keys[pygame.K_UP]) and self.player.on_ground:
            self.player.jump()
        self.player.update(dt, self.tiles)
        # update enemies
        def walkable(cell):
            r,c = cell
            # walkable if cell and cell below is ground or it's ground itself - naive but fine
            rows, cols = len(self.grid), len(self.grid[0])
            if not (0 <= r < rows and 0 <= c < cols): return False
            # can't step into a tile that is solid
            if self.grid[r][c] == 1: return False
            return True
        for e in list(self.enemies):
            e.update(dt, self.player, walkable)
            # collision with player
            if e.rect.colliderect(self.player.rect):
                # simple damage
                self.player.health -= 25 * dt
                # push back
                dirv = (self.player.pos - e.pos)
                if dirv.length() > 0:
                    self.player.pos += dirv.normalize()*30*dt
            if e.health <= 0:
                self.enemies.remove(e)
                self.score += 50
                # explode particles
                for i in range(12):
                    vel = Vec(random.uniform(-80,80), random.uniform(-200, -20))
                    self.particles.append(Particle(e.pos+Vec(e.w/2,e.h/2), vel, 1.2, 4))
        # items collision
        for it in list(self.items):
            if it.rect.colliderect(self.player.rect):
                self.player.inventory[it.kind] = self.player.inventory.get(it.kind,0) + 1
                self.item_effect(it.kind)
                self.items.remove(it)
                self.score += 5
        # update particles
        for p in list(self.particles):
            p.update(dt)
            if p.life <= 0:
                self.particles.remove(p)
        # spawn enemies occasionally
        self.spawn_timer += dt
        if self.spawn_timer > 9.0:
            self.spawn_timer = 0
            if len(self.enemies) < 12:
                self.spawn_enemy()
        # die?
        if self.player.health <= 0:
            self.running = False
    def draw_grid(self, surf):
        for r in range(len(self.grid)):
            for c in range(len(self.grid[0])):
                if self.grid[r][c]:
                    pygame.draw.rect(surf, PLATFORM_COLOR, (c*TILE - self.camera.x, r*TILE - self.camera.y, TILE, TILE))
    def draw(self, surf):
        surf.fill(BG)
        self.draw_grid(surf)
        for it in self.items:
            it.draw(surf, self.camera)
        for e in self.enemies:
            e.draw(surf, self.camera)
        self.player.draw(surf, self.camera)
        for p in self.particles:
            p.draw(surf)
        # HUD & inventory
        hud = pygame.Surface((WIDTH, 64))
        hud.set_alpha(220)
        hud.fill((20,20,30))
        surf.blit(hud, (0, HEIGHT-64))
        txt = FONT.render(f"Score: {self.score}  Time: {int(self.time)}s  Items: {self.player.inventory}", True, (240,240,240))
        surf.blit(txt, (12, HEIGHT-56))
        # mini map (very small)
        mm_w, mm_h = 160, 64
        mini = pygame.Surface((mm_w, mm_h))
        mini.fill((10,10,15))
        cell_w = mm_w / COLS; cell_h = mm_h / ROWS
        for r in range(ROWS):
            for c in range(COLS):
                if self.grid[r][c]:
                    mini.fill(PLATFORM_COLOR, rect=pygame.Rect(c*cell_w, r*cell_h, cell_w, cell_h))
        # player marker
        pr = (self.player.pos.x / (COLS*TILE) * mm_w, self.player.pos.y / (ROWS*TILE) * mm_h)
        pygame.draw.circle(mini, PLAYER_COLOR, (int(pr[0]), int(pr[1])), 3)
        surf.blit(mini, (WIDTH-mm_w-12, 8))
        if self.paused:
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((0,0,0,150))
            surf.blit(overlay, (0,0))
            ph = FONT.render("PAUSED — Press P to resume. Press Q to quit. S to save, L to load", True, (255,255,255))
            surf.blit(ph, (WIDTH//2 - ph.get_width()//2, HEIGHT//2-10))
        if self.show_help:
            lines = [
                "Controls: A/D or ←/→ to move, W/SPACE/↑ to jump",
                "P = Pause, H = Toggle help, S = Save, L = Load, R = Respawn grid, Esc = Quit",
                "Collect items, avoid enemies, survive as long as possible!"
            ]
            y = 80
            for ln in lines:
                surf.blit(FONT.render(ln, True, (230,230,230)), (12, y))
                y += 22

def main():
    game = Game()
    dt = 0
    keys = pygame.key.get_pressed()
    while True:
        CLOCK.tick(60)
        dt = CLOCK.get_time() / 1000.0
        keys = pygame.key.get_pressed()
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                return
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    return
                if ev.key == pygame.K_p:
                    game.paused = not game.paused
                if ev.key == pygame.K_h:
                    game.show_help = not game.show_help
                if ev.key == pygame.K_s:
                    game.save()
                if ev.key == pygame.K_l:
                    game.load()
                if ev.key == pygame.K_r:
                    # regenerate level & reposition
                    game.grid = generate_level(ROWS, COLS)
                    game.tiles = tile_rects(game.grid)
                    game.player.pos = Vec(64, (ROWS-3)*TILE - 40)
                    game.enemies.clear()
                    for i in range(5):
                        game.enemies.append(Enemy(random.randint(200, WIDTH-120), random.randint(0, HEIGHT-120), game.grid))
                    game.items.clear()
                    for _ in range(8):
                        c = random.randint(2, COLS-4)
                        r = random.randint(2, ROWS-6)
                        game.items.append(Item(c*TILE+6, r*TILE+6, random.choice(["potion","coin","speed"])))
                if ev.key == pygame.K_q and game.paused:
                    return
                if ev.key in (pygame.K_SPACE, pygame.K_w, pygame.K_UP):
                    game.player.jump()
            if ev.type == pygame.USEREVENT+1:
                # speed buff expire
                game.player.speed = max(220, game.player.speed - 30)
        if not game.running:
            # simple game over screen
            SCREEN.fill((10,10,10))
            go = FONT.render(f"GAME OVER — Score: {game.score}. Press R to restart or Esc to quit", True, (230,230,230))
            SCREEN.blit(go, (WIDTH//2 - go.get_width()//2, HEIGHT//2 - 12))
            pygame.display.flip()
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT: return
                if ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE: return
                    if ev.key == pygame.K_r:
                        main()  # restart fresh
            continue
        game.update(dt, keys)
        game.camera.follow(game.player)
        game.draw(SCREEN)
        pygame.display.flip()

if __name__ == "__main__":
    main()
