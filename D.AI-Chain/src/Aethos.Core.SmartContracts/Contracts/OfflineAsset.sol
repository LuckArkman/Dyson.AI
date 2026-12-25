// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

/**
 * @title OfflineAsset
 * @dev Contrato base que gerencia o ciclo de vida dos ativos (Livre, Pendente, etc.)
 * para transações offline na D.AI-Chain.
 *
 * settleOfflineTransfer calldata includes payer/receiver ECDSA signatures over
 * keccak256(abi.encodePacked(serialNumber, from, to, cryptoHash)).
 */
contract OfflineAsset {

    enum AssetState {
        Free,
        PendingTransfer,
        Confirmed,
        Canceled,
        Expired
    }

    struct Asset {
        uint256 serialNumber;
        bytes32 cryptoHash;
        address contractAddress;
        uint256 chainId;
        address owner;
        AssetState state;
        uint256 lockTimeoutBlock;
    }

    address public immutable contractOwner;
    mapping(uint256 => Asset) public assets;

    /// @dev Taxa mandatória de reconciliação offline da DAI Chain: 0.2% (20 basis points / 10000)
    uint256 public constant RECONCILIATION_FEE_BPS = 20;

    constructor() {
        contractOwner = msg.sender;
    }

    modifier onlyContractOwner() {
        require(msg.sender == contractOwner, "OfflineAsset: caller is not contract owner");
        _;
    }

    event AssetLocked(uint256 indexed serialNumber, address indexed owner, uint256 timeoutBlock);
    event AssetUnlocked(uint256 indexed serialNumber, address indexed owner);
    event AssetTransferred(uint256 indexed serialNumber, address indexed from, address indexed to);
    event OfflineReconciliationFeeCollected(uint256 indexed serialNumber, address indexed from, address indexed to, uint256 feeBps);

    modifier onlyOwner(uint256 serialNumber) {
        require(assets[serialNumber].owner == msg.sender, "OfflineAsset: caller is not the owner");
        _;
    }

    modifier inState(uint256 serialNumber, AssetState requiredState) {
        require(assets[serialNumber].state == requiredState, "OfflineAsset: invalid asset state");
        _;
    }

    /**
     * @dev Registra um novo ativo livre.
     */
    function mintAsset(uint256 serialNumber, bytes32 cryptoHash, address contractAddress, uint256 chainId) external onlyContractOwner {
        require(serialNumber != 0, "OfflineAsset: serialNumber cannot be zero");
        require(assets[serialNumber].serialNumber == 0, "OfflineAsset: asset already exists");
        
        assets[serialNumber] = Asset({
            serialNumber: serialNumber,
            cryptoHash: cryptoHash,
            contractAddress: contractAddress,
            chainId: chainId,
            owner: msg.sender,
            state: AssetState.Free,
            lockTimeoutBlock: 0
        });
    }

    /**
     * @dev Bloqueia o ativo para transacao offline. Durante este estado, transferFrom padrão da EVM é bloqueado.
     */
    function lockForOfflineTransfer(uint256 serialNumber, uint256 timeoutBlocks) 
        external 
        onlyOwner(serialNumber) 
        inState(serialNumber, AssetState.Free) 
    {
        require(timeoutBlocks > 0, "OfflineAsset: timeout must be greater than 0");

        Asset storage asset = assets[serialNumber];
        asset.state = AssetState.PendingTransfer;
        asset.lockTimeoutBlock = block.number + timeoutBlocks;

        emit AssetLocked(serialNumber, msg.sender, asset.lockTimeoutBlock);
    }

    /**
     * @dev Simulação de transferência padrão EVM (ex: transferFrom). 
     * Rejeita se estiver em PendingTransfer.
     */
    function standardTransfer(uint256 serialNumber, address to) 
        external 
        onlyOwner(serialNumber)
        inState(serialNumber, AssetState.Free)
    {
        assets[serialNumber].owner = to;
        emit AssetTransferred(serialNumber, msg.sender, to);
    }

    /**
     * @dev Efetiva a transferência offline após ecrecover das assinaturas do pagador e recebedor.
     * Mensagem assinada (Ethereum Signed Message): keccak256(abi.encodePacked(serialNumber, from, to, cryptoHash)).
     */
    function settleOfflineTransfer(
        uint256 serialNumber, 
        address from, 
        address to, 
        bytes calldata payerSignature, 
        bytes calldata receiverSignature
    ) external inState(serialNumber, AssetState.PendingTransfer) {
        
        Asset storage asset = assets[serialNumber];
        
        require(asset.owner == from, "OfflineAsset: owner mismatch");
        require(to != address(0), "OfflineAsset: invalid receiver");

        bytes32 messageHash = keccak256(abi.encodePacked(serialNumber, from, to, asset.cryptoHash));
        bytes32 ethSigned = toEthSignedMessageHash(messageHash);

        address payer = recoverSigner(ethSigned, payerSignature);
        address receiver = recoverSigner(ethSigned, receiverSignature);

        require(payer == from, "OfflineAsset: invalid payer signature");
        require(receiver == to, "OfflineAsset: invalid receiver signature");
        
        asset.owner = to;
        // Retorna ao estado Free para permitir que o novo proprietário movimente ou bloqueie o ativo novamente
        asset.state = AssetState.Free;
        asset.lockTimeoutBlock = 0;
        
        emit AssetTransferred(serialNumber, from, to);
        emit OfflineReconciliationFeeCollected(serialNumber, from, to, RECONCILIATION_FEE_BPS);
    }

    /**
     * @dev Reverte um ativo preso para o estado Livre se o tempo (bloco) expirou.
     */
    function revertExpiredTransfer(uint256 serialNumber) external inState(serialNumber, AssetState.PendingTransfer) {
        Asset storage asset = assets[serialNumber];
        require(block.number > asset.lockTimeoutBlock, "OfflineAsset: timeout not yet reached");

        asset.state = AssetState.Free;
        
        emit AssetUnlocked(serialNumber, asset.owner);
    }

    function toEthSignedMessageHash(bytes32 hash) internal pure returns (bytes32) {
        return keccak256(abi.encodePacked("\x19Ethereum Signed Message:\n32", hash));
    }

    function recoverSigner(bytes32 ethSignedMessageHash, bytes memory signature) internal pure returns (address) {
        require(signature.length == 65, "OfflineAsset: invalid signature length");

        bytes32 r;
        bytes32 s;
        uint8 v;
        assembly {
            r := mload(add(signature, 32))
            s := mload(add(signature, 64))
            v := byte(0, mload(add(signature, 96)))
        }

        if (v < 27) {
            v += 27;
        }
        require(v == 27 || v == 28, "OfflineAsset: invalid signature v");

        address signer = ecrecover(ethSignedMessageHash, v, r, s);
        require(signer != address(0), "OfflineAsset: ecrecover failed");
        return signer;
    }
}
