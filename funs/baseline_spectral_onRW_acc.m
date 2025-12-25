function [V E F P R nmi avgent AR ACC C] = baseline_spectral_onRW_acc(Prob,numClust,truth,projev)
% % 使用转移矩阵 K 进行谱聚类。聚类是通过在归一化拉普拉斯矩阵的前 'numClust' 个特征向量上运行 k-means 算法来实现的。
% 输入：
% K: N x N 的相似度矩阵。
% numClust: 期望的聚类簇数。
% truth: N x 1 的向量，表示真实的聚类标签（ground truth）。
% projev: 需要返回的拉普拉斯矩阵的前 'projev' 个特征向量。初始化为1.5
% 输出：
% V: 拉普拉斯矩阵的前 'projev' 个特征向量。
% E: 拉普拉斯矩阵的前 'projev' 个特征值。
% F, P, R, nmi, avgent, AR: F-score（F值）、Precision（精确率）、Recall（召回率）、归一化互信息（NMI）、平均熵（Average Entropy）、调整兰德指数（Adjusted Rand Index）。
% C: 获得的聚类标签。

% spectral clustering using transition matrix K. Clustering is done by
% running k-means on the top-'numClust' eigenvectors of the normalized Laplacian
% INPUT:
% K: N x N similarity matrix. 
% numClust: desired number of clusters
% truth: N x 1 vector of ground truth clustering
% projev: number of top eigenvectors to return in V
% OUTPUT:
% V: top-'projev' eigenvectors of the Laplacian
% E: top-'projev' eigenvalues of the Laplacian
% F, P, R, nmi, avgent, AR: F-score, Precision, Recall, normalized mutual
% information, average entropy, Avg Rand Index
% C: obtained cluster labels 

%     [p,~]=eigs(Prob',1);
%     p=p/sum(p);
%     P=(diag(p)*Prob+Prob'*diag(p))/2;
% numEV :需要计计算特征值的数量。自定义簇数*1.5（比例）
% E：拉普拉斯矩阵的前 'projev' 个特征值
% V: 拉普拉斯矩阵的前 'projev' 个特征向量
% [V,Eval,F,P,R,nmi,avgent,AR,ACC,C] = baseline_spectral_onRW_acc(P_hat,numClust,gt,projev);
% function [V E F P R nmi avgent AR ACC C] = baseline_spectral_onRW_acc(Prob,numClust,truth,projev)
% Prob=P_hat拉普拉斯矩阵
    numEV = numClust*projev;
    opts.disp = 0;

    % 确保Prob是对阵矩阵
    Prob=(Prob+Prob')/2;
    
    % [输出：特征值 特征向量]=eigs(拉普拉斯矩阵，向上取整ceil的特征值数量，lm最大特征值，opts)
    % 计算 Prob(拉普拉斯矩阵的 ceil(numEV) 个最大特征值及其对应的特征向量
    [V E] = eigs(Prob,ceil(numEV),'lm',opts);  
    % 从特征向量中提取前numClust:5列，U：主成分（前5列）
    U = V(:,1:ceil(numClust*1));
    
    %[U E] = eig(L);   
    %[E1 I] = sort(diag(E));  %sort in increasing order
    %U = U(:,I(end-numEV+1:end));
    


    % 计算U的范数，然后U的每一行除以对应的范数（norm_mat)
    if (1)
    % 对U每个元素平方，计算行和，再取根号：n*1列
    % 复制操作，n*numClust:5列 norm_mat的维度和U相同
    % 对矩阵 U 的每一行计算向量的欧几里得范数（长度)
    norm_mat = repmat(sqrt(sum(U.*U,2)),1,size(U,2));
    %%avoid divide by zero
    % size(norm_mat,1)=行数,循环每一行
    % 如果norm_mat的每行第一个元素==0，令这一行=1（防止除0）
    for i=1:size(norm_mat,1)
        if (norm_mat(i,1)==0)
            norm_mat(i,:) = 1;
        end
    end
    % 将主成分特征向量除以对应的范数
    U = U./norm_mat;
    end
    %fprintf('running k-means...\n');
    % 得到归一化后的主成分特征值向量U

    % 运行 K-means 聚类算法 10 次，并每次计算聚类结果与真实标签（truth）之间的性能指标
    for i=1:10
        % C{i}聚类结果
        % kmeans(归一化的主成分分析，如果簇类中心没分到任何样本，丢弃）
        C{i} = kmeans(U,numClust,'EmptyAction','drop');
        % compute_f()计算聚类结果的 F 值（F-score）、精确率（Pi）和召回率（Recall）
        [Fi(i),Pi(i),Ri(i)] = compute_f(truth,C{i});
        % Accuracy()计算聚类结果的准确率（Accuracy）
        ACCi(i) = Accuracy(C{i},double(truth));
        % compute_nmi()计算聚类结果的标准化互信息（NMI）和平均熵（Average Entropy）
        [A nmii(i) avgenti(i)] = compute_nmi(truth,C{i});
        % 检查真实标签 truth 中是否包含 0,truth 中包含 0，说明标签是从 0 开始编号的
        %RandIndex()计算聚类结果的 Rand Index、互信息和 Homogeneity Index
        if (min(truth)==0)
            [ARi(i),RIi(i),MIi(i),HIi(i)]=RandIndex(truth+1,C{i});
        else
            [ARi(i),RIi(i),MIi(i),HIi(i)]=RandIndex(truth,C{i});
        end       
    end
    % ACC(1): 存储准确率的平均值mean
    % ACC(2): 存储准确率的标准差std
    ACC(1)=mean(ACCi);% ACC(2) = std(ACCi);
    F(1) = mean(Fi); %F(2) = std(Fi);
    P(1) = mean(Pi); %P(2) = std(Pi);
    R(1) = mean(Ri); %R(2) = std(Ri);
    nmi(1) = mean(nmii); %nmi(2) = std(nmii);
    avgent(1) = mean(avgenti); %avgent(2) = std(avgenti);
    AR(1) = mean(ARi); %AR(2) = std(ARi);
    
    %fprintf('F: %f(%f)\n', F(1), std(Fi));
    %fprintf('P: %f(%f)\n', P(1), std(Pi));    
    %fprintf('R: %f(%f)\n', R(1), std(Ri));
%     fprintf('nmi: %f(%f)\n', nmi(1), std(nmii));
    %fprintf('avgent: %f(%f)\n', avgent(1), std(avgenti));
    %fprintf('AR: %f(%f)\n', AR(1), std(ARi));
    
    