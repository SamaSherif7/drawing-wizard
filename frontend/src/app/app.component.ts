import {
  AfterViewInit,
  Component,
  ElementRef,
  HostListener,
  OnDestroy,
  ViewChild
} from '@angular/core';
import { CommonModule } from '@angular/common';
import { HttpClient } from '@angular/common/http';
import { firstValueFrom } from 'rxjs';

import {
  SketchSelectorComponent,
  SketchPreset
} from './sketch-selector/sketch-selector.component';

const VERTEX_SHADER = `
attribute vec2 aPos;
void main() {
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

const FRAGMENT_SHADER = `
precision highp float;
uniform float uTime;
uniform vec2 uResolution;
uniform vec2 uMouse;
uniform vec3 uBaseColor;
uniform vec3 uAccentColor;
uniform float uSpeed;
uniform float uIntensity;
uniform float uScale;
uniform vec2 uOffset;
uniform float uMouseInfluence;
uniform float uGrain;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float noise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = hash21(i);
  float b = hash21(i + vec2(1.0, 0.0));
  float c = hash21(i + vec2(0.0, 1.0));
  float d = hash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbm(vec2 p) {
  float v = 0.0;
  float a = 0.5;
  mat2 rot = mat2(0.8, 0.6, -0.6, 0.8);
  for (int i = 0; i < 5; i++) {
    v += a * noise(p);
    p = rot * p * 2.02;
    a *= 0.5;
  }
  return v;
}

vec3 applyGrain(vec3 col, vec2 fragCoord) {
  float g = (hash21(fragCoord + fract(uTime * 17.3)) - 0.5) * uGrain * 0.16;
  return max(col + g, 0.0);
}

void main() {
  vec2 uv = gl_FragCoord.xy / uResolution.xy;
  vec2 m = (uMouse - 0.5) * uMouseInfluence;
  float t = uTime * uSpeed;

  float horizon = 0.34 + uOffset.y * 0.35 + m.y * 0.08;
  float dy = (uv.y - horizon) * uScale;

  float slit = exp(-abs(dy) * 78.0) * 1.4;
  float halo = exp(-abs(dy) * 10.5) * 0.55;

  float above = smoothstep(-0.02, 0.04, dy);
  float mistNoise = fbm(vec2(
    uv.x * 3.4 * uScale + uOffset.x * 2.0 + m.x * 0.5,
    uv.y * 2.2 - t * 0.18
  ));
  float mist = above * exp(-max(dy, 0.0) * 3.6) * (0.45 + 0.75 * mistNoise);

  float xFade = smoothstep(0.0, 0.22, uv.x) * smoothstep(1.0, 0.78, uv.x);
  float energy = (slit + halo * 0.85 + mist * 0.75) * (0.35 + 0.65 * xFade) * uIntensity;

  vec3 col = uBaseColor;
  col += mix(uAccentColor, vec3(1.0), smoothstep(0.65, 1.35, energy)) * energy;
  col = applyGrain(col, gl_FragCoord.xy);
  gl_FragColor = vec4(col, 1.0);
}`;

interface Metrics {
  score: number;
  edge_alignment: number;
  sharpness_laplacian_variance: number;
  contrast_std: number;
  near_clipped_pixel_fraction: number;
  method: string;
}

interface RealismEvaluation {
  anatomy: number;
  proportions: number;
  material_realism: number;
  sketch_consistency: number;
  artifact_quality: number;
  explanation?: string;
}

interface Attempt {
  model: string;
  metrics: Metrics;
  realism_score: number;
  realism_evaluation: RealismEvaluation;
  reason?: string;
}

interface ApiResult {
  image_base64: string;
  model: string;
  metrics: Metrics;
  realism_score: number;
  realism_evaluation: RealismEvaluation;
  reason: string;
  comparison?: string;
  attempts: Attempt[];
  accepted_by_agent: boolean;
}

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, SketchSelectorComponent],
  templateUrl: './app.component.html',
  styleUrl: './app.component.css'
})
export class AppComponent implements AfterViewInit, OnDestroy {

  @ViewChild('starfield', { static: true })
  private starfieldCanvas!: ElementRef<HTMLCanvasElement>;

  file: File | null = null;
  previewUrl: string | null = null;
  generatedUrl = '';
  result: ApiResult | null = null;
  loading = false;
  error = '';
  isDragging = false;

  selectedPresetId: string | null = null;
  selectedPresetName = '';

  private cleanupStarfield: (() => void) | null = null;

  constructor(private http: HttpClient) {}

  ngAfterViewInit(): void {
    this.cleanupStarfield = this.initializeStarfield();
  }

  ngOnDestroy(): void {
    this.cleanupStarfield?.();
    this.clearPreviewUrl();
  }

  private clearPreviewUrl(): void {
    if (this.previewUrl) {
      URL.revokeObjectURL(this.previewUrl);
      this.previewUrl = null;
    }
  }

  private setSelectedFile(
    file: File,
    presetId: string | null = null,
    presetName = ''
  ): void {
    this.clearPreviewUrl();

    this.file = file;
    this.previewUrl = URL.createObjectURL(file);
    this.selectedPresetId = presetId;
    this.selectedPresetName = presetName;

    this.result = null;
    this.generatedUrl = '';
    this.error = '';
  }

  // Select a preset sketch from the gallery.
  async selectPreset(preset: SketchPreset): Promise<void> {
    try {
      this.error = '';

      const blob = await firstValueFrom(
        this.http.get(preset.src, {
          responseType: 'blob'
        })
      );

      // The dev server returns index.html (status 200) for missing files,
      // so make sure we really received an image.
      if (!blob.type.startsWith('image/')) {
        throw new Error(
          `Expected an image from ${preset.src} but got "${blob.type}"`
        );
      }

      const file = new File(
        [blob],
        `${preset.id}.png`,
        { type: blob.type }
      );

      this.setSelectedFile(file, preset.id, preset.name);

    } catch (error) {
      console.error('Could not load preset sketch:', error);
      this.error = `Could not load ${preset.name}. Check that its image exists in the assets folder.`;
    }
  }

  // Validate and select an image (from the file picker or a drop).
  private handleFile(file: File): void {
    if (!file.type.startsWith('image/')) {
      this.error = 'Please select a valid image.';
      return;
    }

    if (file.size > 12 * 1024 * 1024) {
      this.error = 'Image must be 12 MB or smaller.';
      return;
    }

    // No preset: clears the highlight in the selector.
    this.setSelectedFile(file);
  }

  // Select an image using the file picker.
  onFile(event: Event): void {
    const input = event.target as HTMLInputElement;
    const selectedFile = input.files?.[0];

    if (selectedFile) {
      this.handleFile(selectedFile);
    }

    input.value = '';
  }

  // ----- Drag and drop -----

  onDragOver(event: DragEvent): void {
    event.preventDefault();
    if (event.dataTransfer) {
      event.dataTransfer.dropEffect = 'copy';
    }
    this.isDragging = true;
  }

  onDragLeave(event: DragEvent): void {
    event.preventDefault();

    // Ignore leave events fired when moving over child elements.
    const zone = event.currentTarget as HTMLElement;
    if (event.relatedTarget && zone.contains(event.relatedTarget as Node)) {
      return;
    }

    this.isDragging = false;
  }

  onDrop(event: DragEvent): void {
    event.preventDefault();
    this.isDragging = false;

    const droppedFile = event.dataTransfer?.files?.[0];

    if (droppedFile) {
      this.handleFile(droppedFile);
    }
  }

  // Stop the browser from opening a file that is dropped outside the box.
  @HostListener('window:dragover', ['$event'])
  onWindowDragOver(event: DragEvent): void {
    event.preventDefault();
  }

  @HostListener('window:drop', ['$event'])
  onWindowDrop(event: DragEvent): void {
    event.preventDefault();
    this.isDragging = false;
  }

  generate(): void {
    if (!this.file || this.loading) return;

    this.loading = true;
    this.error = '';
    this.result = null;
    this.generatedUrl = '';

    const data = new FormData();
    data.append('file', this.file);

    this.http.post<ApiResult>(
      'http://localhost:8000/api/generate',
      data
    ).subscribe({
      next: response => {
        this.result = response;
        this.generatedUrl =
          'data:image/png;base64,' + response.image_base64;

        this.loading = false;
      },
      error: error => {
        this.error = error.error?.detail ||
          'Generation failed. Check that the backend, checkpoints, and Gemini API key are configured.';

        this.loading = false;
      }
    });
  }

  private initializeStarfield(): () => void {
    const canvas = this.starfieldCanvas.nativeElement;
    const gl = canvas.getContext('webgl', {
      alpha: false,
      antialias: false
    });

    if (!gl) {
      return () => {};
    }

    const compileShader = (
      type: number,
      source: string
    ): WebGLShader | null => {
      const shader = gl.createShader(type);

      if (!shader) return null;

      gl.shaderSource(shader, source);
      gl.compileShader(shader);

      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        console.error(
          'Unable to compile starfield shader:',
          gl.getShaderInfoLog(shader)
        );

        gl.deleteShader(shader);
        return null;
      }

      return shader;
    };

    const vertexShader = compileShader(
      gl.VERTEX_SHADER,
      VERTEX_SHADER
    );

    const fragmentShader = compileShader(
      gl.FRAGMENT_SHADER,
      FRAGMENT_SHADER
    );

    if (!vertexShader || !fragmentShader) {
      if (vertexShader) gl.deleteShader(vertexShader);
      if (fragmentShader) gl.deleteShader(fragmentShader);
      return () => {};
    }

    const program = gl.createProgram();

    if (!program) {
      gl.deleteShader(vertexShader);
      gl.deleteShader(fragmentShader);
      return () => {};
    }

    gl.attachShader(program, vertexShader);
    gl.attachShader(program, fragmentShader);
    gl.linkProgram(program);

    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      console.error(
        'Unable to link starfield program:',
        gl.getProgramInfoLog(program)
      );

      gl.deleteProgram(program);
      gl.deleteShader(vertexShader);
      gl.deleteShader(fragmentShader);
      return () => {};
    }

    const buffer = gl.createBuffer();

    if (!buffer) {
      gl.deleteProgram(program);
      gl.deleteShader(vertexShader);
      gl.deleteShader(fragmentShader);
      return () => {};
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);

    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([
        -1, -1, 1, -1, -1, 1,
        -1, 1, 1, -1, 1, 1
      ]),
      gl.STATIC_DRAW
    );

    const position = gl.getAttribLocation(program, 'aPos');

    gl.useProgram(program);
    gl.enableVertexAttribArray(position);
    gl.vertexAttribPointer(
      position,
      2,
      gl.FLOAT,
      false,
      0,
      0
    );

    const uniform = (name: string) =>
      gl.getUniformLocation(program, name);

    const target = { x: 0.5, y: 0.5 };
    const mouse = { x: 0.5, y: 0.5 };

    const onMove = (event: PointerEvent) => {
      target.x = event.clientX / (window.innerWidth || 1);
      target.y = 1 - event.clientY / (window.innerHeight || 1);
    };

    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 1.5);

      canvas.width = Math.max(
        1,
        Math.floor(canvas.clientWidth * dpr)
      );

      canvas.height = Math.max(
        1,
        Math.floor(canvas.clientHeight * dpr)
      );

      gl.viewport(0, 0, canvas.width, canvas.height);
    };

    resize();

    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(canvas);

    window.addEventListener('pointermove', onMove);

    let animationFrame = 0;
    const start = performance.now();

    const render = (now: number) => {
      mouse.x += (target.x - mouse.x) * 0.04;
      mouse.y += (target.y - mouse.y) * 0.04;

      gl.useProgram(program);

      gl.uniform1f(
        uniform('uTime'),
        (now - start) * 0.001
      );

      gl.uniform2f(
        uniform('uResolution'),
        canvas.width,
        canvas.height
      );

      gl.uniform2f(
        uniform('uMouse'),
        mouse.x,
        mouse.y
      );

      gl.uniform3f(
        uniform('uBaseColor'),
        0.0157,
        0.0157,
        0.0235
      );

      gl.uniform3f(
        uniform('uAccentColor'),
        16 / 255,
        105 / 255,
        117 / 255
      );

      gl.uniform1f(uniform('uSpeed'), 0);
      gl.uniform1f(uniform('uIntensity'), 0.45);
      gl.uniform1f(uniform('uScale'), 0.5);
      gl.uniform2f(uniform('uOffset'), 0, -0.95);
      gl.uniform1f(uniform('uMouseInfluence'), 1);
      gl.uniform1f(uniform('uGrain'), 0.25);

      gl.drawArrays(gl.TRIANGLES, 0, 6);

      animationFrame = requestAnimationFrame(render);
    };

    animationFrame = requestAnimationFrame(render);

    return () => {
      cancelAnimationFrame(animationFrame);
      resizeObserver.disconnect();
      window.removeEventListener('pointermove', onMove);

      gl.deleteBuffer(buffer);
      gl.deleteShader(vertexShader);
      gl.deleteShader(fragmentShader);
      gl.deleteProgram(program);
    };
  }
}