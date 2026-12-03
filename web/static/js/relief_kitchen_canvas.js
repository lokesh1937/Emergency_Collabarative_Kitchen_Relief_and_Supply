/**
 * Relief Kitchen 2D HTML5 Canvas Visualizer
 * Uses Overcooked-AI sprite sheets (chefs.png, terrain.png, objects.png)
 * with synchronous preloading so rendering is consistent from frame 0.
 */

class ReliefKitchenCanvasRenderer {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas.getContext('2d');

    this.tileSize = 64;
    this.grid = [];
    this.width = 7;
    this.height = 7;
    this.workstations = [];

    this.frames = [];
    this.currentFrameIdx = 0;
    this.interpProgress = 0.0;
    this.isPlaying = false;
    this.playbackSpeed = 1.0;
    this.lastTimestamp = 0;
    this.rafId = null;

    // Delivery van dispatch animation state
    this.lastMealsSeen = 0;
    this.vanX = 28;
    this.vanDispatched = false;
    this.vanTimer = 0;

    this.spritesLoaded = false;
    this.sprites = {};
    this.atlases = {};
    this.loadPromise = this.loadSpriteAssets();
  }

  async loadSpriteAssets() {
    const sheets = ['chefs', 'terrain', 'objects'];
    try {
      await Promise.all(
        sheets.map(async (name) => {
          const resp = await fetch(`/static/sprites/${name}.json?v=4`);
          if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${name}.json`);
          this.atlases[name] = await resp.json();

          const img = new Image();
          img.src = `/static/sprites/${name}.png?v=4`;
          await new Promise((resolve, reject) => {
            img.onload = resolve;
            img.onerror = () => reject(new Error(`Failed to decode ${name}.png`));
          });
          this.sprites[name] = img;
        })
      );
      this.spritesLoaded = true;
    } catch (err) {
      console.error('Sprite preload error:', err);
      this.spritesLoaded = false;
    }
  }

  drawSprite(sheetName, frameName, dx, dy, dw, dh) {
    if (!this.spritesLoaded || !this.sprites[sheetName] || !this.atlases[sheetName]) {
      return false;
    }
    const frameData = this.atlases[sheetName].frames?.[frameName];
    if (!frameData || !frameData.frame) return false;

    const { x, y, w, h } = frameData.frame;
    this.ctx.imageSmoothingEnabled = false;
    this.ctx.drawImage(this.sprites[sheetName], x, y, w, h, dx, dy, dw, dh);
    return true;
  }

  async init(gridData) {
    await this.loadPromise;
    this.grid = gridData.grid;
    this.width = gridData.width;
    this.height = gridData.height;
    this.workstations = gridData.workstations;

    this.canvas.width = this.width * this.tileSize;
    this.canvas.height = this.height * this.tileSize + 52;

    this.render();
  }

  setFrames(frames) {
    this.pause();
    this.frames = frames || [];
    this.currentFrameIdx = 0;
    this.interpProgress = 0.0;
    this.lastMealsSeen = 0;
    this.vanX = 28;
    this.vanDispatched = false;
    this.render();
    this.notifyFrame();
  }

  play() {
    if (!this.frames.length) return;
    if (this.currentFrameIdx >= this.frames.length - 1) {
      this.currentFrameIdx = 0;
      this.interpProgress = 0.0;
      this.lastMealsSeen = 0;
      this.vanX = 28;
      this.vanDispatched = false;
    }
    if (this.isPlaying) return;
    this.isPlaying = true;
    this.lastTimestamp = performance.now();
    this.rafId = requestAnimationFrame((t) => this.animationLoop(t));
  }

  pause() {
    this.isPlaying = false;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
  }

  reset() {
    this.pause();
    this.currentFrameIdx = 0;
    this.interpProgress = 0.0;
    this.lastMealsSeen = 0;
    this.vanX = 28;
    this.vanDispatched = false;
    this.render();
    this.notifyFrame();
  }

  setSpeed(speed) {
    this.playbackSpeed = speed;
  }

  notifyFrame() {
    if (window.onFrameChanged && this.frames.length > 0) {
      window.onFrameChanged(
        this.frames[this.currentFrameIdx],
        this.currentFrameIdx,
        this.frames.length
      );
    }
  }

  animationLoop(timestamp) {
    if (!this.isPlaying) return;

    const delta = Math.min((timestamp - this.lastTimestamp) / 1000.0, 0.1);
    this.lastTimestamp = timestamp;

    const stepDuration = 0.42 / this.playbackSpeed;
    this.interpProgress += delta / stepDuration;

    if (this.interpProgress >= 1.0) {
      this.interpProgress = 0.0;
      this.currentFrameIdx++;
      this.notifyFrame();

      const currF = this.frames[this.currentFrameIdx];
      if (currF && currF.meals_delivered > this.lastMealsSeen) {
        this.lastMealsSeen = currF.meals_delivered;
        this.vanDispatched = true;
        this.vanTimer = 0;
      }

      if (this.currentFrameIdx >= this.frames.length - 1) {
        this.currentFrameIdx = this.frames.length - 1;
        this.isPlaying = false;
        this.render();
        if (window.onPlaybackFinished) window.onPlaybackFinished();
        return;
      }
    }

    if (this.vanDispatched) {
      this.vanTimer += delta;
      this.vanX = 28 + Math.min(this.vanTimer * 180, this.canvas.width - 120);
      if (this.vanTimer > 1.8) {
        this.vanDispatched = false;
        this.vanX = 28;
      }
    }

    this.render();
    if (this.isPlaying) {
      this.rafId = requestAnimationFrame((t) => this.animationLoop(t));
    }
  }

  render() {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

    this.drawTerrain();
    this.drawWorkstations();
    this.drawAgents();
    this.drawDeliveryBay();
  }

  drawTerrain() {
    const ctx = this.ctx;
    const ts = this.tileSize;

    for (let r = 0; r < this.height; r++) {
      for (let c = 0; c < this.width; c++) {
        const char = this.grid[r][c];
        const x = c * ts;
        const y = r * ts;

        // Always draw base floor first
        if (!this.drawSprite('terrain', 'floor.png', x, y, ts, ts)) {
          ctx.fillStyle = (r + c) % 2 === 0 ? '#e6d7bd' : '#dccab0';
          ctx.fillRect(x, y, ts, ts);
        }

        // Draw counter walls
        if (char === 'X') {
          if (!this.drawSprite('terrain', 'counter.png', x, y, ts, ts)) {
            ctx.fillStyle = '#a47e54';
            ctx.fillRect(x, y, ts, ts);
          }
        } else {
          // Subtle tile seam for crisp grid readability
          ctx.strokeStyle = 'rgba(0, 0, 0, 0.08)';
          ctx.lineWidth = 1;
          ctx.strokeRect(x, y, ts, ts);
        }
      }
    }
  }

  drawWorkstations() {
    const ctx = this.ctx;
    const ts = this.tileSize;
    const currF = this.frames[this.currentFrameIdx] || {};
    const stationsState = currF.stations || {};

    this.workstations.forEach((w) => {
      const [r, c] = w.coord;
      const x = c * ts;
      const y = r * ts;
      const stState = stationsState[`${r}_${c}`];

      // Base counter behind all stations
      this.drawSprite('terrain', 'counter.png', x, y, ts, ts);

      if (w.type.includes('stove')) {
        this.drawSprite('terrain', 'pot.png', x, y, ts, ts);
        if (stState) {
          if (stState.contents === 'cooked_stew') {
            this.drawSprite('objects', 'soup-onion-cooked.png', x + 4, y + 2, ts - 8, ts - 8);
            this.drawStationBadge(x, y, ts, 'READY', '#10b981');
          } else {
            const stage = Math.max(1, Math.min(3, 4 - Math.ceil((stState.timer || 1) / 2)));
            this.drawSprite('objects', `soup-onion-${stage}-cooking.png`, x + 4, y + 2, ts - 8, ts - 8);
            const pct = Math.max(0.15, Math.min(1, (5 - (stState.timer || 0)) / 5));
            this.drawProgressBar(x, y, ts, pct, '#f59e0b');
          }
        }
      } else if (w.type.includes('sink')) {
        this.drawSprite('terrain', 'dishes.png', x, y, ts, ts);
        ctx.fillStyle = 'rgba(56, 189, 248, 0.22)';
        ctx.fillRect(x + 8, y + 8, ts - 16, ts - 16);
        if (stState) {
          this.drawSprite('objects', 'onion.png', x + 12, y + 10, ts - 24, ts - 24);
          if (stState.contents === 'washed_veg') {
            this.drawStationBadge(x, y, ts, 'WASHED', '#38bdf8');
          } else {
            const pct = Math.max(0.25, (2 - (stState.timer || 0)) / 2);
            this.drawProgressBar(x, y, ts, pct, '#38bdf8');
          }
        }
      } else if (w.type.includes('cutting')) {
        // Subtle wooden cutting board on counter
        ctx.fillStyle = '#d6b484';
        ctx.fillRect(x + 10, y + 14, ts - 20, ts - 28);
        ctx.strokeStyle = '#6b4c2a';
        ctx.lineWidth = 1.5;
        ctx.strokeRect(x + 10, y + 14, ts - 20, ts - 28);

        if (stState) {
          const objSprite = stState.contents === 'chopped_veg' ? 'tomato.png' : 'onion.png';
          this.drawSprite('objects', objSprite, x + 14, y + 12, ts - 28, ts - 28);
          if (stState.contents === 'chopped_veg') {
            this.drawStationBadge(x, y, ts, 'CHOPPED', '#f59e0b');
          } else {
            const pct = Math.max(0.2, (3 - (stState.timer || 0)) / 3);
            this.drawProgressBar(x, y, ts, pct, '#f59e0b');
          }
        }
      } else if (w.type.includes('pantry') || w.type.includes('storage')) {
        this.drawSprite('terrain', 'onions.png', x, y, ts, ts);
      } else if (w.type.includes('packaging')) {
        this.drawSprite('objects', 'dish.png', x + 10, y + 10, ts - 20, ts - 20);
      } else if (w.type.includes('delivery')) {
        this.drawSprite('terrain', 'serve.png', x, y, ts, ts);
      }

      // Station letter tag at top-left corner
      const shortTag = w.id || '';
      if (shortTag) {
        ctx.fillStyle = 'rgba(15, 20, 26, 0.72)';
        ctx.fillRect(x + 3, y + 3, 20, 13);
        ctx.fillStyle = '#e5e7eb';
        ctx.font = '600 9px monospace';
        ctx.fillText(shortTag, x + 6, y + 12);
      }
    });
  }

  drawProgressBar(x, y, ts, pct, color) {
    const ctx = this.ctx;
    const w = ts - 16;
    ctx.fillStyle = 'rgba(0, 0, 0, 0.65)';
    ctx.fillRect(x + 8, y + ts - 10, w, 5);
    ctx.fillStyle = color;
    ctx.fillRect(x + 8, y + ts - 10, w * pct, 5);
  }

  drawStationBadge(x, y, ts, text, color) {
    const ctx = this.ctx;
    ctx.fillStyle = 'rgba(15, 20, 26, 0.85)';
    ctx.fillRect(x + 6, y + ts - 16, ts - 12, 13);
    ctx.fillStyle = color;
    ctx.font = '700 9px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(text, x + ts / 2, y + ts - 6);
    ctx.textAlign = 'left';
  }

  drawAgents() {
    if (!this.frames || this.frames.length === 0) return;

    const ctx = this.ctx;
    const ts = this.tileSize;

    const currF = this.frames[this.currentFrameIdx];
    const nextF = this.frames[Math.min(this.currentFrameIdx + 1, this.frames.length - 1)];

    Object.keys(currF.agents).forEach((a_id) => {
      const a_curr = currF.agents[a_id];
      const a_next = nextF.agents[a_id] || a_curr;

      // Smooth interpolation between discrete step tiles
      const dr = a_next.pos[0] - a_curr.pos[0];
      const dc = a_next.pos[1] - a_curr.pos[1];
      const r = a_curr.pos[0] + dr * this.interpProgress;
      const c = a_curr.pos[1] + dc * this.interpProgress;

      // Slight walking bobble while translating between tiles
      const isMoving = Math.abs(dr) + Math.abs(dc) > 0;
      const bob = isMoving ? Math.sin(this.interpProgress * Math.PI * 2) * 2.0 : 0;

      const px = c * ts + ts / 2;
      const py = r * ts + ts / 2 + bob;

      // Determine Overcooked orientation from travel delta first, then facing vector
      let dirStr = 'SOUTH';
      const dirVec = isMoving ? [dr, dc] : (a_curr.facing || [1, 0]);
      if (dirVec[0] < 0) dirStr = 'NORTH';
      else if (dirVec[0] > 0) dirStr = 'SOUTH';
      else if (dirVec[1] > 0) dirStr = 'EAST';
      else if (dirVec[1] < 0) dirStr = 'WEST';

      const hatColors = {
        chef_agent_1: 'bluehat',
        chef_agent_2: 'greenhat',
        logistics_agent_1: 'redhat'
      };
      const hat = hatColors[a_id] || 'bluehat';
      const held = a_curr.held || 'empty';

      // Overcooked-AI two-layer compositing:
      // 1) Base chef + carried item sprite
      let baseFrame = `${dirStr}.png`;
      if (held === 'raw_veg' || held === 'washed_veg') {
        baseFrame = `${dirStr}-onion.png`;
      } else if (held === 'chopped_veg') {
        baseFrame = `${dirStr}-tomato.png`;
      } else if (held === 'cooked_stew') {
        baseFrame = `${dirStr}-soup-onion.png`;
      } else if (held === 'packed_meal') {
        baseFrame = `${dirStr}-dish.png`;
      }

      const spriteSize = 54;
      const drawX = Math.round(px - spriteSize / 2);
      const drawY = Math.round(py - spriteSize / 2);

      // Soft ground shadow
      ctx.fillStyle = 'rgba(0, 0, 0, 0.24)';
      ctx.beginPath();
      ctx.ellipse(px, r * ts + ts / 2 + 20, 16, 6, 0, 0, Math.PI * 2);
      ctx.fill();

      const drewBase = this.drawSprite('chefs', baseFrame, drawX, drawY, spriteSize, spriteSize);
      const drewHat = this.drawSprite('chefs', `${dirStr}-${hat}.png`, drawX, drawY, spriteSize, spriteSize);

      if (!drewBase || !drewHat) {
        ctx.fillStyle = hat === 'bluehat' ? '#2563eb' : (hat === 'greenhat' ? '#16a34a' : '#dc2626');
        ctx.beginPath();
        ctx.arc(px, py, 16, 0, Math.PI * 2);
        ctx.fill();
      }

      // Compact role identifier badge
      const shortNames = {
        chef_agent_1: 'C1',
        chef_agent_2: 'C2',
        logistics_agent_1: 'R1'
      };
      const tag = shortNames[a_id] || 'A';
      ctx.fillStyle = 'rgba(15, 20, 26, 0.85)';
      ctx.fillRect(px - 11, py + 17, 22, 12);
      ctx.fillStyle = '#f8fafc';
      ctx.font = '700 9px monospace';
      ctx.textAlign = 'center';
      ctx.fillText(tag, px, py + 26);
      ctx.textAlign = 'left';
    });
  }

  drawDeliveryBay() {
    const ctx = this.ctx;
    const ts = this.tileSize;
    const bayY = this.height * ts;
    const bayH = 52;
    const currF = this.frames[this.currentFrameIdx] || { meals_delivered: 0, target_meals: 2 };
    const meals = currF.meals_delivered || 0;
    const target = currF.target_meals || 2;

    // Dispatch road lane
    ctx.fillStyle = '#181e26';
    ctx.fillRect(0, bayY, this.canvas.width, bayH);
    ctx.strokeStyle = '#2d3748';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, bayY);
    ctx.lineTo(this.canvas.width, bayY);
    ctx.stroke();

    // Road center dashes
    ctx.strokeStyle = '#475569';
    ctx.setLineDash([12, 10]);
    ctx.beginPath();
    ctx.moveTo(0, bayY + bayH / 2);
    ctx.lineTo(this.canvas.width, bayY + bayH / 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Vector Ambulance / Relief Van (clean geometric vehicle, no emoji)
    const vx = this.vanX;
    const vy = bayY + 11;
    ctx.fillStyle = '#f1f5f9';
    ctx.fillRect(vx, vy + 4, 42, 22);
    ctx.fillStyle = '#cbd5e1';
    ctx.fillRect(vx + 42, vy + 10, 14, 16); // cab
    ctx.fillStyle = '#38bdf8';
    ctx.fillRect(vx + 45, vy + 12, 8, 6); // windshield
    ctx.fillStyle = '#ef4444';
    ctx.fillRect(vx + 16, vy + 9, 8, 3);
    ctx.fillRect(vx + 18.5, vy + 6.5, 3, 8);
    // Wheels
    ctx.fillStyle = '#0f172a';
    ctx.beginPath();
    ctx.arc(vx + 11, vy + 27, 4.5, 0, Math.PI * 2);
    ctx.arc(vx + 44, vy + 27, 4.5, 0, Math.PI * 2);
    ctx.fill();

    // Right-aligned dispatch status text
    ctx.fillStyle = '#cbd5e1';
    ctx.font = '600 11px sans-serif';
    ctx.textAlign = 'right';
    const statusText = this.vanDispatched
      ? `DISPATCHING TO HOSPITAL (${meals}/${target})`
      : `DISPATCH BAY V1 · ${meals}/${target} MEALS LOADED`;
    ctx.fillText(statusText, this.canvas.width - 14, bayY + 30);
    ctx.textAlign = 'left';
  }
}

window.ReliefKitchenCanvasRenderer = ReliefKitchenCanvasRenderer;
window.OvercookedCanvasRenderer = ReliefKitchenCanvasRenderer;
