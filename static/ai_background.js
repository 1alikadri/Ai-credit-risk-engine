// static/ai_background.js
const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(
    75,
    window.innerWidth / window.innerHeight,
    0.1,
    1000
);

const renderer = new THREE.WebGLRenderer({
    alpha: true,
    antialias: true
});

renderer.setSize(window.innerWidth, window.innerHeight);
renderer.domElement.id = "ai-background";
document.body.appendChild(renderer.domElement);

camera.position.z = 60;

const nodes = [];
const nodeCount = 70;

const nodeGeometry = new THREE.SphereGeometry(0.5, 16, 16);
const nodeMaterial = new THREE.MeshBasicMaterial({ color: 0x00ffff });

for (let i = 0; i < nodeCount; i++) {
    const node = new THREE.Mesh(nodeGeometry, nodeMaterial);

    node.position.x = (Math.random() - 0.5) * 100;
    node.position.y = (Math.random() - 0.5) * 100;
    node.position.z = (Math.random() - 0.5) * 100;

    node.velocity = {
        x: (Math.random() - 0.5) * 0.08,
        y: (Math.random() - 0.5) * 0.08,
        z: (Math.random() - 0.5) * 0.08
    };

    nodes.push(node);
    scene.add(node);
}

const lineMaterial = new THREE.LineBasicMaterial({
    color: 0x00ffff,
    transparent: true,
    opacity: 0.25
});

let connections = [];

function animate() {
    requestAnimationFrame(animate);

    for (const node of nodes) {
        node.position.x += node.velocity.x;
        node.position.y += node.velocity.y;
        node.position.z += node.velocity.z;

        if (node.position.x > 50 || node.position.x < -50) node.velocity.x *= -1;
        if (node.position.y > 50 || node.position.y < -50) node.velocity.y *= -1;
        if (node.position.z > 50 || node.position.z < -50) node.velocity.z *= -1;
    }

    for (const line of connections) {
        scene.remove(line);
        line.geometry.dispose();
    }
    connections = [];

    for (let i = 0; i < nodes.length; i++) {
        for (let j = i + 1; j < nodes.length; j++) {
            const dist = nodes[i].position.distanceTo(nodes[j].position);

            if (dist < 18) {
                const points = [nodes[i].position, nodes[j].position];
                const geometry = new THREE.BufferGeometry().setFromPoints(points);
                const line = new THREE.Line(geometry, lineMaterial);
                scene.add(line);
                connections.push(line);
            }
        }
    }

    renderer.render(scene, camera);
}

animate();

window.addEventListener("resize", () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
});