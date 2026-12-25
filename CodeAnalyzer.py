import os
import re
import json

def analyze_directory(base_path, project_name, output_file):
    print(f"Starting analysis for {project_name} at {base_path}...")
    
    ignore_dirs = {'.git', 'bin', 'obj', 'node_modules', '.vs', '.idea', 'dist', 'build'}
    allowed_exts = {'.cs', '.ts', '.js', '.xaml', '.csproj', '.json'}
    
    report = []
    report.append(f"# {project_name} - Deep Codebase Analysis")
    report.append("This document contains a structured breakdown of the codebase architecture, extracted classes, interfaces, methods, and configurations.")
    
    total_files = 0
    parsed_files = 0
    
    for root, dirs, files in os.walk(base_path):
        dirs[:] = [d for d in dirs if d not in ignore_dirs]
        
        for file in files:
            total_files += 1
            ext = os.path.splitext(file)[1].lower()
            if ext not in allowed_exts:
                continue
                
            file_path = os.path.join(root, file)
            rel_path = os.path.relpath(file_path, base_path)
            
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
            except Exception:
                continue
                
            parsed_files += 1
            report.append(f"\n## File: `{rel_path}`")
            
            if ext == '.cs':
                # Extract namespaces, classes, interfaces, and methods
                classes = re.findall(r'(?:public|private|protected|internal)?\s*(?:static|sealed|abstract)?\s*(class|interface|record|struct)\s+(\w+)', content)
                methods = re.findall(r'(?:public|private|protected|internal)\s+(?:static|virtual|override|async)?\s*[\w<>,\[\]]+\s+(\w+)\s*\(', content)
                
                if classes:
                    report.append("**Structures:** " + ", ".join([f"{t} {n}" for t, n in classes]))
                if methods:
                    report.append("**Methods:** " + ", ".join(set(methods)))
                    
            elif ext in ['.js', '.ts']:
                classes = re.findall(r'class\s+(\w+)', content)
                functions = re.findall(r'(?:function\s+(\w+)|(?:const|let|var)\s+(\w+)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[^=]*)\s*=>)', content)
                # flatten functions
                funcs = [f[0] or f[1] for f in functions if f[0] or f[1]]
                
                if classes:
                    report.append("**Classes:** " + ", ".join(classes))
                if funcs:
                    report.append("**Functions:** " + ", ".join(set(funcs)))
                    
            elif ext == '.csproj':
                pkgs = re.findall(r'<PackageReference\s+Include="([^"]+)"\s+Version="([^"]+)"', content)
                if pkgs:
                    report.append("**NuGet Packages:**\n" + "\n".join([f"- {p[0]} (v{p[1]})" for p in pkgs]))
                    
            elif file == 'package.json':
                try:
                    data = json.loads(content)
                    deps = data.get('dependencies', {})
                    devDeps = data.get('devDependencies', {})
                    report.append("**NPM Dependencies:**\n" + "\n".join([f"- {k}: {v}" for k, v in deps.items()]))
                    report.append("**NPM DevDependencies:**\n" + "\n".join([f"- {k}: {v}" for k, v in devDeps.items()]))
                except:
                    pass
            elif ext == '.xaml':
                report.append(f"**XAML UI Component** ({len(content)} bytes)")
                
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("\n".join(report))
        
    print(f"Finished {project_name}. Scanned {total_files} files, extracted data from {parsed_files} files.")
    print(f"Report saved to {output_file}")

if __name__ == "__main__":
    artifacts_dir = "/home/mplopes/.gemini/antigravity-ide/brain/4a7849fa-3bae-462b-89c2-91c73c776838"
    
    analyze_directory("/run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/Orquestrador", "Orquestrador", os.path.join(artifacts_dir, "orquestrador_full_analysis.md"))
    analyze_directory("/run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/D.AI-Chain", "D.AI-Chain", os.path.join(artifacts_dir, "d_ai_chain_full_analysis.md"))
    analyze_directory("/run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/Dyson.AI", "Dyson.AI", os.path.join(artifacts_dir, "dyson_mobile_full_analysis.md"))
    analyze_directory("/run/media/mplopes/ee7e457f-33e4-46d1-be30-bd521c0e6f6e/Dyson.AI/dyson_web-main", "Frontend", os.path.join(artifacts_dir, "dyson_web_full_analysis.md"))
