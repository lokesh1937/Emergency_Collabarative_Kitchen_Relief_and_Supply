/**
 * Relief Kitchen 2D HTML5 Canvas Visualizer
 * Renders 60 FPS smooth agent animations, kitchen counters, cooking pots, and item handoffs
 * using sprite sheets and textures.
 */

class ReliefKitchenCanvasRenderer {
  constructor(canvasId) {
    this.canvas = document.getElementById(canvasId);
    this.ctx = this.canvas.getContext('2d');

    // Layout configuration
    this.tileSize = 64;
    this.grid = [];
    this.width = 7;
    this.height = 7;
    this.workstations = [];

    // Animation & playback state
    this.frames = [];
    this.currentFrameIdx = 0;
    this.interpProgress = 0.0; // 0.0 to 1.0 between discrete steps
    this.isPlaying = false;
    this.playbackSpeed = 1.0;
    this.lastTimestamp = 0;

    // Delivery bay vehicle state
    this.deliveryVehicle = {
      active: false,
      x: 0,
      y: 0,
      label: "Ambulance Van V1"
    };

    // Color definitions (Overcooked fallback palette)
    this.colors = {
      counterTop: '#D2B48C',
      counterBorder: '#8B5A2B',
      floor1: '#F5E6CA',
      floor2: '#EAD7B7',
      stoveTop: '#374151',
      stoveCoil: '#EF4444',
      sinkWater: '#38BDF8',
      agentColors: {
        chef_agent_1: '#0284C7',
        chef_agent_2: '#059669',
        logistics_agent_1: '#DC2626'
      }
    };

    // Sprite assets management
    this.spritesLoaded = false;
    this.sprites = {};
    this.atlases = {};
    this.loadSpriteAssets();
  }

  async loadSpriteAssets() {
    try {
      const sheets = ['chefs', 'terrain', 'objects'];
      const loadPromises = sheets.map(async (name) => {
        // Fetch JSON atlas
        const resp = await fetch(`/static/sprites/${name}.json`);
        if (!resp.ok) throw new Error(`Failed to load ${name}.json`);
        this.atlases[name] = await resp.json();

        // Load PNG image
        const img = new Image();
        img.src = `/static/sprites/${name}.png`;
        await new Promise((resolve, reject) => {
          img.onload = resolve;
          img.onerror = reject;
        });
        this.sprites[name] = img;
      });

      await Promise.all(loadPromises);
      this.spritesLoaded = true;
      console.log("✓ Overcooked sprite sheets and atlases loaded successfully!");
      this.render();
    } catch (e) {
      console.warn("Using vector fallback graphics (Sprites note):", e.message);
      this.spritesLoaded = false;
    }
  }

  drawSprite(sheetName, frameName, dx, dy, dw, dh) {
    if (!this.spritesLoaded || !this.sprites[sheetName] || !this.atlases[sheetName]) {
      return false;
    }
    const atlas = this.atlases[sheetName];
    const frameData = atlas.frames ? atlas.frames[frameName] : null;
    if (!frameData || !frameData.frame) return false;

    const { x, y, w, h } = frameData.frame;
    this.ctx.imageSmoothingEnabled = false; // Pixel-perfect rendering
    this.ctx.drawImage(this.sprites[sheetName], x, y, w, h, dx, dy, dw, dh);
    return true;
  }

  init(gridData) {
    this.grid = gridData.grid;
    this.width = gridData.width;
    this.height = gridData.height;
    this.workstations = gridData.workstations;

    this.canvas.width = this.width * this.tileSize;
    this.canvas.height = this.height * this.tileSize + 60; // extra space for delivery exit bay

    this.drawInitialGrid();
  }

  setFrames(frames) {
    this.frames = frames;
    this.currentFrameIdx = 0;
    this.interpProgress = 0.0;
    this.render();
  }

  play() {
    this.isPlaying = true;
    this.lastTimestamp = performance.now();
    requestAnimationFrame((t) => this.animationLoop(t));
  }

  pause() {
    this.isPlaying = false;
  }

  reset() {
    this.currentFrameIdx = 0;
    this.interpProgress = 0.0;
    this.render();
  }

  setSpeed(speed) {
    this.playbackSpeed = speed;
  }

  animationLoop(timestamp) {
    if (!this.isPlaying) return;

    const delta = (timestamp - this.lastTimestamp) / 1000.0;
    this.lastTimestamp = timestamp;

    // Advance interpolation progress (step duration: 0.6s at 1x speed)
    const stepDuration = 0.6 / this.playbackSpeed;
    this.interpProgress += delta / stepDuration;

    if (this.interpProgress >= 1.0) {
      this.interpProgress = 0.0;
      this.currentFrameIdx++;
      if (this.currentFrameIdx >= this.frames.length - 1) {
        this.currentFrameIdx = this.frames.length - 1;
        this.isPlaying = false;
        if (window.onPlaybackFinished) window.onPlaybackFinished();
      }
    }

    this.render();

    if (this.isPlaying) {
      requestAnimationFrame((t) => this.animationLoop(t));
    }
  }

  render() {
    const ctx = this.ctx;
    ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);

    // 1. Draw Kitchen Floor & Counters
    this.drawTerrain();

    // 2. Draw Workstations
    this.drawWorkstations();

    // 3. Draw Moving Agents
    this.drawAgents();

    // 4. Draw Delivery Loading Bay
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

        if (char === 'X') {
          // Countertop Sprite
          const drawn = this.drawSprite('terrain', 'counter.png', x, y, ts, ts);
          if (!drawn) {
            // Vector fallback
            ctx.fillStyle = this.colors.counterTop;
            ctx.fillRect(x, y, ts, ts);
            ctx.strokeStyle = this.colors.counterBorder;
            ctx.lineWidth = 3;
            ctx.strokeRect(x + 1.5, y + 1.5, ts - 3, ts - 3);
            ctx.fillStyle = 'rgba(255, 255, 255, 0.2)';
            ctx.fillRect(x + 4, y + 4, ts - 8, 4);
          }
        } else {
          // Walkable Floor Sprite
          const drawn = this.drawSprite('terrain', 'floor.png', x, y, ts, ts);
          if (!drawn) {
            // Vector fallback (Checkered warm tile)
            ctx.fillStyle = (r + c) % 2 === 0 ? this.colors.floor1 : this.colors.floor2;
            ctx.fillRect(x, y, ts, ts);
            ctx.strokeStyle = 'rgba(0, 0, 0, 0.04)';
            ctx.lineWidth = 1;
            ctx.strokeRect(x, y, ts, ts);
          }
        }
      }
    }
  }

  drawWorkstations() {
    const ctx = this.ctx;
    const ts = this.tileSize;

    this.workstations.forEach((w) => {
      const [r, c] = w.coord;
      const x = c * ts;
      const y = r * ts;

      // STOVE (S)
      if (w.type.includes('stove')) {
        const drawn = this.drawSprite('terrain', 'pot.png', x, y, ts, ts);
        if (!drawn) {
          ctx.fillStyle = this.colors.stoveTop;
          ctx.fillRect(x + 4, y + 4, ts - 8, ts - 8);
          ctx.strokeStyle = this.colors.stoveCoil;
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.arc(x + ts / 2, y + ts / 2, ts / 4, 0, Math.PI * 2);
          ctx.stroke();

          ctx.fillStyle = '#9CA3AF';
          ctx.beginPath();
          ctx.arc(x + ts / 2, y + ts / 2, ts / 5, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = '#4B5563';
          ctx.stroke();

          ctx.fillStyle = '#F59E0B';
          ctx.font = '16px sans-serif';
          ctx.fillText('🍲', x + ts / 2 - 8, y + ts / 2 + 6);
        }
      }

      // SINK (K)
      else if (w.type.includes('sink')) {
        const drawn = this.drawSprite('terrain', 'dishes.png', x, y, ts, ts);
        if (!drawn) {
          ctx.fillStyle = '#CBD5E1';
          ctx.fillRect(x + 6, y + 6, ts - 12, ts - 12);
          ctx.fillStyle = this.colors.sinkWater;
          ctx.fillRect(x + 10, y + 10, ts - 20, ts - 20);
          ctx.font = '18px sans-serif';
          ctx.fillText('💧', x + ts / 2 - 9, y + ts / 2 + 7);
        }
      }

      // CUTTING STATION (C)
      else if (w.type.includes('cutting')) {
        const drawn = this.drawSprite('terrain', 'counter.png', x, y, ts, ts);
        ctx.font = '22px sans-serif';
        ctx.fillText('🔪', x + ts / 2 - 11, y + ts / 2 + 8);
      }

      // PANTRY STORAGE (I)
      else if (w.type.includes('pantry') || w.type.includes('storage')) {
        const drawn = this.drawSprite('terrain', 'onions.png', x, y, ts, ts);
        if (!drawn) {
          ctx.fillStyle = '#D97706';
          ctx.fillRect(x + 6, y + 6, ts - 12, ts - 12);
          ctx.font = '18px sans-serif';
          ctx.fillText('📦', x + ts / 2 - 9, y + ts / 2 + 7);
        }
      }

      // DELIVERY COUNTER (D)
      else if (w.type.includes('delivery') || w.type.includes('packaging')) {
        const drawn = this.drawSprite('terrain', 'serve.png', x, y, ts, ts);
        if (!drawn) {
          ctx.fillStyle = '#64748B';
          ctx.fillRect(x + 4, y + 4, ts - 8, ts - 8);
          ctx.strokeStyle = '#FBBF24';
          ctx.lineWidth = 2;
          ctx.strokeRect(x + 4, y + 4, ts - 8, ts - 8);
          ctx.font = '20px sans-serif';
          ctx.fillText('⭐', x + ts / 2 - 10, y + ts / 2 + 8);
        }
      }
    });
  }

  drawAgents() {
    if (!this.frames || this.frames.length === 0) return;

    const ctx = this.ctx;
    const ts = this.tileSize;

    const currF = this.frames[this.currentFrameIdx];
    const nextF = this.frames[Math.min(this.currentFrameIdx + 1, this.frames.length - 1)];

    Object.keys(currF.agents).forEach((a_id) => {
      const a_curr = currF.agents[a_id];
      const a_next = nextF.agents[a_id];

      // Interpolate position smoothly
      const r = a_curr.pos[0] + (a_next.pos[0] - a_curr.pos[0]) * this.interpProgress;
      const c = a_curr.pos[1] + (a_next.pos[1] - a_curr.pos[1]) * this.interpProgress;

      const px = c * ts + ts / 2;
      const py = r * ts + ts / 2;

      // Facing orientation: NORTH, SOUTH, EAST, WEST
      const facing = a_curr.facing || [0, 1];
      let dirStr = 'SOUTH';
      if (facing[0] < 0) dirStr = 'NORTH';
      else if (facing[0] > 0) dirStr = 'SOUTH';
      else if (facing[1] > 0) dirStr = 'EAST';
      else if (facing[1] < 0) dirStr = 'WEST';

      // Hat color identifier
      const hatColors = {
        chef_agent_1: 'bluehat',
        chef_agent_2: 'greenhat',
        logistics_agent_1: 'redhat'
      };
      const hat = hatColors[a_id] || 'bluehat';
      const held = a_curr.held;

      // Determine frame name based on held item
      let chefFrame = `${dirStr}-${hat}.png`;
      if (held === 'raw_veg' || held === 'chopped_veg') {
        chefFrame = `${dirStr}-onion.png`;
      } else if (held === 'cooked_stew') {
        chefFrame = `${dirStr}-soup-onion.png`;
      } else if (held === 'packed_meal') {
        chefFrame = `${dirStr}-dish.png`;
      }

      // Try sprite rendering
      const agentW = 48;
      const agentH = 48;
      const drawn = this.drawSprite('chefs', chefFrame, px - agentW / 2, py - agentH / 2, agentW, agentH);

      if (!drawn) {
        // Fallback vector drawing
        const color = this.colors.agentColors[a_id] || '#0284C7';
        ctx.save();
        ctx.shadowColor = 'rgba(0, 0, 0, 0.3)';
        ctx.shadowBlur = 8;
        ctx.shadowOffsetY = 4;
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.arc(px, py, 19, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#FFFFFF';
        ctx.lineWidth = 2.5;
        ctx.stroke();
        ctx.restore();

        // Hat
        ctx.fillStyle = '#FFFFFF';
        ctx.beginPath();
        ctx.arc(px, py - 6, 12, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = '#CBD5E1';
        ctx.lineWidth = 1;
        ctx.stroke();

        // Eyes
        const eyeDx = facing[1] * 5;
        const eyeDy = facing[0] * 5;
        ctx.fillStyle = '#0F172A';
        ctx.beginPath();
        ctx.arc(px + eyeDx - 3, py - 4 + eyeDy, 2, 0, Math.PI * 2);
        ctx.arc(px + eyeDx + 3, py - 4 + eyeDy, 2, 0, Math.PI * 2);
        ctx.fill();

        if (held && held !== 'empty') {
          const itemIcons = {
            raw_veg: '🥕',
            washed_veg: '🥗',
            chopped_veg: '🥣',
            cooked_stew: '🍲',
            packed_meal: '📦'
          };
          ctx.font = '16px sans-serif';
          ctx.fillText(itemIcons[held] || '🥣', px + eyeDx * 2 - 8, py + eyeDy * 2 + 6);
        }
      }
    });
  }

  drawDeliveryBay() {
    const ctx = this.ctx;
    const ts = this.tileSize;
    const bayY = this.height * ts;

    // Loading bay floor
    ctx.fillStyle = '#1E293B';
    ctx.fillRect(0, bayY, this.canvas.width, 60);

    ctx.strokeStyle = '#334155';
    ctx.lineWidth = 2;
    ctx.strokeRect(0, bayY, this.canvas.width, 60);

    // Hazard stripes
    ctx.fillStyle = '#FBBF24';
    for (let x = 10; x < this.canvas.width; x += 40) {
      ctx.beginPath();
      ctx.moveTo(x, bayY + 5);
      ctx.lineTo(x + 15, bayY + 5);
      ctx.lineTo(x, bayY + 15);
      ctx.fill();
    }

    // Vehicle in bay
    ctx.font = '22px sans-serif';
    ctx.fillText('🚑', 40, bayY + 42);

    ctx.fillStyle = '#F8FAFC';
    ctx.font = 'bold 12px sans-serif';
    ctx.fillText('EXPEDITION BAY: Ambulance Van V1 (Ready for Trauma Hospital)', 80, bayY + 38);
  }

  drawInitialGrid() {
    this.render();
  }
}

// Global exports for accessibility and compatibility
window.ReliefKitchenCanvasRenderer = ReliefKitchenCanvasRenderer;
window.OvercookedCanvasRenderer = ReliefKitchenCanvasRenderer;
