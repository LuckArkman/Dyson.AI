// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

interface IAethosBridge {
    function stateRoots(uint256 l2BlockNumber) external view returns (bytes32);
}

interface IERC20 {
    function transfer(address to, uint256 amount) external returns (bool);
}

/**
 * @title EscapeHatch
 * @dev Mecanismo Censor-Resistance. Permite que o usuario force a retirada via L1 (Ethereum)
 * utilizando Provas Criptograficas de Inclusao (Merkle Proof) caso os Validadores L2 entrem em divergencia.
 * Fail-closed: proofs default invalid until verified against the L1 state root.
 */
contract EscapeHatch {
    IAethosBridge public immutable aethosBridge;
    IERC20 public immutable token;

    // Mapeamento simples para prevenir double spending emergency exits.
    mapping(address => bool) public hasExited;

    event EmergencyExitInitiated(address indexed user, uint256 amount);

    constructor(address _bridge, address _token) {
        require(_bridge != address(0) && _token != address(0), "EscapeHatch: zero address");
        aethosBridge = IAethosBridge(_bridge);
        token = IERC20(_token);
    }

    /**
     * @dev Processa um saque forçado ignorando o sequenciador L2.
     * @param l2BlockNumber O bloco de referencia guardado na Aethos Bridge.
     * @param amount O balanco criptografico do usuário exigido.
     * @param proof Merkle Proof para o backend que o usuario estava la.
     */
    function triggerEscapeHatch(uint256 l2BlockNumber, uint256 amount, bytes32[] calldata proof) external {
        require(!hasExited[msg.sender], "EscapeHatch: Saque ja completado anteriormente.");

        bytes32 targetStateRoot = aethosBridge.stateRoots(l2BlockNumber);
        require(targetStateRoot != bytes32(0), "EscapeHatch: Raiz Inexistente.");

        // O hash da sua folha na Árvore de Merkle da EVM
        bytes32 leaf = keccak256(abi.encodePacked(msg.sender, amount));

        bool isProofValid = verifyMerkleProof(proof, targetStateRoot, leaf);
        require(isProofValid, "EscapeHatch: Prova de Merkle Fraudulenta.");

        hasExited[msg.sender] = true;
        require(token.transfer(msg.sender, amount), "EscapeHatch: transferencia de tokens falhou.");

        emit EmergencyExitInitiated(msg.sender, amount);
    }

    /**
     * @dev OpenZeppelin-style sorted-pair Merkle proof verification (fail-closed).
     */
    function verifyMerkleProof(
        bytes32[] memory proof,
        bytes32 root,
        bytes32 leaf
    ) internal pure returns (bool) {
        bytes32 computedHash = leaf;

        for (uint256 i = 0; i < proof.length; i++) {
            bytes32 proofElement = proof[i];
            if (computedHash <= proofElement) {
                computedHash = keccak256(abi.encodePacked(computedHash, proofElement));
            } else {
                computedHash = keccak256(abi.encodePacked(proofElement, computedHash));
            }
        }

        return computedHash == root;
    }
}
