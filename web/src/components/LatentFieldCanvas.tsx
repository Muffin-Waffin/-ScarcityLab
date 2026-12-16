import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import type { ThemeMode } from '../types';

/**
 * Theme-aware Three.js 3D WebGL latent manifold visualization.
 * Renders sparse real anchor points alongside generated synthetic manifold points.
 */
export function LatentFieldCanvas({ theme }: { theme: ThemeMode }) {
  const containerRef = useRef<HTMLDivElement>(null);
  const wireMatRef = useRef<THREE.MeshBasicMaterial | null>(null);
  const ptsGeoRef = useRef<THREE.BufferGeometry | null>(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const width = container.clientWidth || 500;
    const height = container.clientHeight || 500;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(44, width / height, 0.1, 100);
    camera.position.set(0, 1.5, 6.8);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(renderer.domElement);

    const gridGeo = new THREE.PlaneGeometry(10, 10, 22, 22);
    const pos = gridGeo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      pos.setZ(i, Math.sin(x * 0.7) * 0.42 + Math.cos(y * 0.7) * 0.42);
    }
    gridGeo.computeVertexNormals();

    const wireMat = new THREE.MeshBasicMaterial({
      color: theme === 'dark' ? 0x334155 : 0xcbd5e1,
      wireframe: true,
      transparent: true,
      opacity: theme === 'dark' ? 0.35 : 0.65,
    });
    wireMatRef.current = wireMat;

    const lattice = new THREE.Mesh(gridGeo, wireMat);
    lattice.rotation.x = -Math.PI / 2.35;
    lattice.position.y = -0.5;
    scene.add(lattice);

    const count = 340;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);

    for (let i = 0; i < count; i++) {
      const x = (Math.random() - 0.5) * 8.2;
      const z = (Math.random() - 0.5) * 7.2;
      const y = Math.sin(x * 0.7) * 0.42 + Math.cos(z * 0.7) * 0.42 + (Math.random() - 0.5) * 0.3;
      positions[i * 3] = x;
      positions[i * 3 + 1] = y - 0.15;
      positions[i * 3 + 2] = z;
    }

    const ptsGeo = new THREE.BufferGeometry();
    ptsGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    ptsGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    ptsGeoRef.current = ptsGeo;

    const ptsMat = new THREE.PointsMaterial({
      size: 0.075,
      vertexColors: true,
      transparent: true,
      opacity: 0.9,
    });
    const points = new THREE.Points(ptsGeo, ptsMat);
    scene.add(points);

    let mouseX = 0;
    let mouseY = 0;
    const onMouseMove = (e: MouseEvent) => {
      mouseX = (e.clientX / window.innerWidth - 0.5) * 0.5;
      mouseY = (e.clientY / window.innerHeight - 0.5) * 0.35;
    };
    window.addEventListener('mousemove', onMouseMove);

    const onResize = () => {
      if (!container) return;
      const w = container.clientWidth || 500;
      const h = container.clientHeight || 500;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', onResize);

    let frameId = 0;
    const clock = new THREE.Clock();
    const animate = () => {
      frameId = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      lattice.rotation.z = t * 0.045;
      points.rotation.y = t * 0.05;
      camera.position.x += (mouseX - camera.position.x) * 0.035;
      camera.position.y += (1.5 - mouseY - camera.position.y) * 0.035;
      camera.lookAt(0, -0.15, 0);
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(frameId);
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('resize', onResize);
      gridGeo.dispose();
      wireMat.dispose();
      ptsGeo.dispose();
      ptsMat.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  // Update Three.js colors seamlessly when Light/Dark theme toggles
  useEffect(() => {
    if (wireMatRef.current) {
      wireMatRef.current.color.setHex(theme === 'dark' ? 0x334155 : 0x94a3b8);
      wireMatRef.current.opacity = theme === 'dark' ? 0.35 : 0.45;
    }
    if (ptsGeoRef.current) {
      const colAttr = ptsGeoRef.current.attributes.color as THREE.BufferAttribute;
      const realColor = new THREE.Color(theme === 'dark' ? 0xf7f6f5 : 0x111111);
      const synthTeal = new THREE.Color(theme === 'dark' ? 0x14b8a6 : 0x0f766e);
      const synthBlue = new THREE.Color(theme === 'dark' ? 0x56b4e9 : 0x0072b2);
      for (let i = 0; i < colAttr.count; i++) {
        const c = i % 5 === 0 ? realColor : i % 2 === 0 ? synthTeal : synthBlue;
        colAttr.setXYZ(i, c.r, c.g, c.b);
      }
      colAttr.needsUpdate = true;
    }
  }, [theme]);

  return (
    <div
      ref={containerRef}
      style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }}
      aria-hidden="true"
    />
  );
}
