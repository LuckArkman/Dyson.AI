const fs = require('fs');
const filePath = '/run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/dyson_web-main/src/components/NetworkGraph.tsx';
let code = fs.readFileSync(filePath, 'utf8');

const replacement = `
  const [graphData, setGraphData] = useState<{ nodes: GraphNode[], links: GraphLink[], tree: TreeItem[], workers: WorkerNode[], totalWorkers: number, totalSpecializedWorkers: number }>({
    nodes: [], links: [], tree: [], workers: [], totalWorkers: 0, totalSpecializedWorkers: 0
  });

  useEffect(() => {
    fetch('http://localhost:5001/api/node/graph-data')
      .then(res => res.json())
      .then((data: any) => {
        if (!data || !data.nodes) return;
        
        let width = 1000;
        let height = 1000;

        const nodes: GraphNode[] = [];
        const links: GraphLink[] = [];
        const tree: TreeItem[] = [];
        const workers: WorkerNode[] = [];
        let totalWorkers = 0;
        let totalSpecializedWorkers = 0;

        const orchestratorId = 'orchestrator';
        nodes.push({
          id: orchestratorId,
          type: 'orchestrator',
          label: 'Orquestrador Dyson',
          radius: 12,
          color: '#10b981',
          targetX: 0,
          targetY: 0,
          parentPath: [orchestratorId]
        });

        const orchestratorItem: TreeItem = {
          id: orchestratorId, label: 'Orquestrador Dyson', type: 'orchestrator', specializedCount: 0, totalCount: 0, children: []
        };
        tree.push(orchestratorItem);

        const aiNodes = data.nodes.filter((n: any) => n.type === 'AiNode');
        const skills = data.nodes.filter((n: any) => n.type === 'Skill');
        
        totalWorkers = aiNodes.length;
        totalSpecializedWorkers = data.links.length;

        // Create skill nodes
        skills.forEach((skill: any, i: number) => {
          const angle = (i / skills.length) * Math.PI * 2;
          const distance = 300;
          const lobeId = skill.id;
          
          nodes.push({
            id: lobeId, type: 'lobe', label: skill.id.toUpperCase(), radius: 8, color: '#34d399',
            targetX: Math.cos(angle) * distance, targetY: Math.sin(angle) * distance, parentPath: [orchestratorId, lobeId]
          });
          links.push({ source: orchestratorId, target: lobeId, type: 'core' });
          
          orchestratorItem.children.push({
            id: lobeId, label: skill.id.toUpperCase(), type: 'lobe', specializedCount: data.links.filter((l: any) => l.target === skill.id).length, totalCount: 0, children: []
          });
        });

        // Create workers (AiNodes)
        aiNodes.forEach((ai: any) => {
          const spec = data.links.find((l: any) => l.source === ai.id);
          const targetNodeId = spec ? spec.target : orchestratorId;
          const structuralParentId = targetNodeId;
          
          workers.push({
            id: ai.id,
            targetNodeId,
            orbitTargetId: undefined,
            structuralParentId,
            isSpecialized: !!spec,
            angle: Math.random() * Math.PI * 2,
            distance: 40 + Math.random() * 80,
            speed: (Math.random() - 0.5) * 0.02,
            color: spec ? '#1bdf96' : '#ffffff',
            radius: spec ? 2.5 : 1.5
          });
        });

        setGraphData({ nodes, links, tree, workers, totalWorkers, totalSpecializedWorkers });
      })
      .catch(console.error);
  }, []);
`;

const startIndex = code.indexOf('const graphData = useMemo(() => {');
const endIndexStr = 'return { nodes, links, tree, workers, totalWorkers, totalSpecializedWorkers };\n  }, []);';
const endIndex = code.indexOf(endIndexStr, startIndex) + endIndexStr.length;

if (startIndex === -1 || endIndex === -1) {
  console.error("COULD NOT FIND START OR END INDEX");
  process.exit(1);
}

code = code.substring(0, startIndex) + replacement.trim() + code.substring(endIndex);
fs.writeFileSync(filePath, code);
console.log("Success");
