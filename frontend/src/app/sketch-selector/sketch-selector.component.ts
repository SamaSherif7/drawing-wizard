import {
  Component,
  ElementRef,
  EventEmitter,
  HostListener,
  Input,
  Output
} from '@angular/core';
import { CommonModule } from '@angular/common';

export interface SketchPreset {
  id: string;
  name: string;
  description: string;
  src: string;
}

@Component({
  selector: 'app-sketch-selector',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './sketch-selector.component.html',
  styleUrl: './sketch-selector.component.css'
})
export class SketchSelectorComponent {

  @Output() sketchSelected = new EventEmitter<SketchPreset>();

  // Lets the parent clear the highlight (e.g. when a custom file is uploaded).
  @Input() set selectedId(value: string | null) {
    this.selectedPresetId = value;
  }

  presets: SketchPreset[] = [
  {
    id: 'converse',
    name: 'Converse Shoe',
    description: '',
    src: 'shoe-sketches/converse.png'
  },
  {
    id: 'sneaker',
    name: 'Sneaker',
    description: '',
    src: 'shoe-sketches/sneaker.png'
  },
  {
    id: 'dress',
    name: 'Dress',
    description: '',
    src: 'shoe-sketches/dress.png'
  },
  {
    id: 'rabbit',
    name: 'Rabbit',
    description: '',
    src: 'shoe-sketches/rabbit.png'
  },
  {
    id: 'baby-shoe',
    name: 'Baby shoe',
    description: '',
    src: 'shoe-sketches/baby-shoe.png'
  },
  {
    id: 'classic-shoe',
    name: 'Classic shoe',
    description: '',
    src: 'shoe-sketches/classic-shoe.png'
  },
  {
    id: 'goat',
    name: 'Goat',
    description: '',
    src: 'shoe-sketches/goat.png'
  },
  {
    id: 'heel',
    name: 'Heel',
    description: '',
    src: 'shoe-sketches/heel.png'
  },
  {
    id: 'pencil',
    name: 'Pencil',
    description: '',
    src: 'shoe-sketches/pencil.png'
  },
  {
    id: 'sports-shoe',
    name: 'Sports shoe',
    description: '',
    src: 'shoe-sketches/sports-shoe.png'
  },
  {
    id: 'air-jordan',
    name: 'Air jordan',
    description: '',
    src: 'shoe-sketches/air-jordan.png'
  },
  {
    id: 'umbrella',
    name: 'Umbrella',
    description: '',
    src: 'shoe-sketches/umbrella.png'
  },
  {
    id: 'flower',
    name: 'Flower',
    description: '',
    src: 'shoe-sketches/flower.png'
  },
  {
    id: 'ball',
    name: 'Ball',
    description: '',
    src: 'shoe-sketches/ball.png'
  },


];

  isOpen = false;
  selectedPresetId: string | null = null;

  constructor(private host: ElementRef<HTMLElement>) {}

  @HostListener('document:click', ['$event'])
  onDocumentClick(event: MouseEvent): void {
    if (this.isOpen && !this.host.nativeElement.contains(event.target as Node)) {
      this.isOpen = false;
    }
  }

  @HostListener('document:keydown.escape')
  onEscape(): void {
    this.isOpen = false;
  }

  toggleDropdown(): void {
    this.isOpen = !this.isOpen;
  }

  selectPreset(preset: SketchPreset): void {
    this.selectedPresetId = preset.id;
    this.isOpen = false;
    this.sketchSelected.emit(preset);
  }
}