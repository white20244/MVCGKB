function [normS_K,normS_K1,num_blocks]=block(S,k)
% 计算 k-block 指标 (符号与论文一致):
%   S_tilde = (S + S')/2 为对称化后的相似度矩阵, L_S 为其 Laplacian,
%   ||S||_K = sum_{i=1}^k lambda_i(L_S),  num_blocks 为 L_S 零特征值个数.
[N,~]=size(S);
S_tilde=(abs(S)+abs(S'))/2;
L_S=diag(S_tilde*ones(N,1))-S_tilde;
eig_L=eig(L_S);
eig_L(eig_L<1e-10)=0;
normS_K=sum(eig_L(1:k));
normS_K1=sum(eig_L(1:k+1));
num_blocks=length(find(eig_L<1e-10));
