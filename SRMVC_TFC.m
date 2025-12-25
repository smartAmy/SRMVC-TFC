function [best_result, best_record, best_time] = SRMVC_TFC(data, gt, numClust, nOrder_range, lambda_range, projev)
    r = 1;  
    kesai = -0.01;             
    max_val = 0;               
    iter_num = 0;
    num_views = length(data);
    nSmp = length(gt);

    for nOrder = nOrder_range
        for lambda = lambda_range
            Xs = cell(1, num_views);
            for iView = 1:num_views
                Xs{iView} = NormalizeFea(double(data{iView}));
            end
            
            S = zeros(nSmp, nSmp, num_views);
            tic; 
            iter_num = iter_num + 1;
            T_CellArray = cell(num_views, nOrder);
            
            for iView = 1:num_views
                Si = constructW_PKN(Xs{iView}', 43, 1);
                di = sum(Si, 1).^(-.5);
                Si = (di' .* di) .* Si;
                Si = (Si + Si')/2;
                S(:,:,iView) = Si;
                T_CellArray{iView, 1} = eye(nSmp);
                T_CellArray{iView, 2} = S(:,:,iView);
                for iOrder2 = 3:nOrder
                    T_CellArray{iView, iOrder2} = 2*S(:,:,iView)*T_CellArray{iView, iOrder2-1}-T_CellArray{iView, iOrder2-2};
                end
            end
            
            [nGraph, nOrder] = size(T_CellArray);
            alpha = ones(1, nGraph)./nGraph;
            beta = ones(nGraph, nOrder)./nOrder;
            
            for iGraph = 1:nGraph
                Ti = zeros(nSmp);
                for iOrder = 1:nOrder
                    Ti = Ti + beta(iGraph, iOrder) * T_CellArray{iGraph, iOrder};
                end
                Tbeta{iGraph} = Ti;
            end
            
            P = Tbeta';
            A = zeros(nSmp,nSmp);
            P_tensor = cat(3, P{:,:});
            p = P_tensor(:);
            
            V = length(data); 
            N = size(data{1},1);
            for k = 1:V
                J{k} = zeros(N,N); 
                T{k} = zeros(N,N); 
                E{k} = zeros(N,N);
                Y1{k} = zeros(N,N);
                W{k} = zeros(N,N);
            end

            J_tensor = cat(3, J{:,:});
            E_tensor = cat(3, E{:,:});
            T_tensor = cat(3, T{:,:});
            Y_tensor = cat(3, Y1{:,:});
            y = Y_tensor(:);
            
            dim1 = N;
            dim2 = N;
            dim3 = V;
            myNorm = 'tSVD_1';
            sX = [N, N, V];
            
            tol = 1e-4;
            iter = 0;
            kesai = -0.01;
            mu = 1e-3; max_mu = 10e10; pho_mu = 2;
            po = 1e-3; max_po = 10e10; pho_po = 1.2;
            max_iter = 100;
            
            while iter < max_iter
                Tpre = T_tensor;
                Epre = E_tensor;
                e = E_tensor(:);
                t = T_tensor(:);
                [j, objV] = wshrinkObj(t - 1/mu*y, 1/mu, sX, 0, 3);
                J_tensor = reshape(j, sX);
                
                for k = 1:V
                    J{k} = J_tensor(:,:,k);
                end
                
                F = [];
                for k = 1:V
                    F = [F; P{k} - T{k} + W{k} / po];
                end
                [Econcat] = solve_l1l2(F, lambda/po);
                
                temp1 = {};
                temp1{1} = 1;
                temp1{2} = size(J{1},1) + 1;
                for k = 3:V
                    temp1{k} = temp1{k-1} + size(J{k-1},1);
                end
                temp2 = {};
                temp2{1} = size(J{1},1);
                for k = 2:V
                    temp2{k} = temp2{k-1} + size(J{k},1);
                end
                for k = 1:V
                    E{k} = Econcat(temp1{k}:temp2{k}, :);
                end
                E_tensor = cat(3, E{:});
                
                for i = 1:V
                    CC{i} = J{i} + Y1{i}/mu;
                    DD{i} = P{i} - E{i} + W{i}/po;
                end
                 
                for j = 1:V
                    M1 = 2 * alpha(j) + mu*eye(nSmp) + po*eye(nSmp);
                    M2 = 2 * A * alpha(j) + mu * CC{j} + po * DD{j};
                    T{j} = (M2 + lambda * eye(size(M2))) \ M1;
                end
                T_tensor = cat(3, T{:});
                
                A1s = zeros(nOrder, nOrder, nGraph);  
                for iGraph = 1:nGraph
                    for iOrder = 1:nOrder
                        for jOrder = iOrder:nOrder  
                            A1s(iOrder, jOrder, iGraph) = sum(sum(T_CellArray{iGraph, iOrder} .* T_CellArray{iGraph, jOrder}));
                            A1s(jOrder, iOrder, iGraph) = A1s(iOrder, jOrder, iGraph);
                        end
                    end
                end
                
                for j = 1:V  
                    grad_beta = zeros(1, nOrder);
                    for k = 1:nOrder
                        grad_beta(k) = sum(sum((A - T_CellArray{j, k}).^2));
                    end
                    
                    H = 2 * alpha(j)^r * A1s(:, :, j); 
                    f = -2 * alpha(j)^r * grad_beta';    
                    
                    opts = optimoptions('quadprog', 'Display', 'none');
                    beta_j = quadprog(H, f, [], [], [], [], zeros(nOrder,1), [], [], opts);
                    
                    beta_j = max(beta_j, 1e-6);       
                    beta(j,:) = beta_j / sum(beta_j); 
                end
            
                Sum_M = cell(1, V); 
                A_M2 = zeros(size(T{1}));
                A_M1 = 0;
                
                for j = 1:V
                    beta_j = beta(j, :);  
                    weighted_Tj = zeros(size(T{j}));
                    for order = 1:nOrder
                        weighted_Tj = weighted_Tj + beta_j(order) * T_CellArray{j, order};
                    end

                    Sum_M{j} = alpha(j) * weighted_Tj;
                    A_M1 = A_M1 + alpha(j) * sum(beta_j);
                    A_M2 = A_M2 + Sum_M{j};
                end
                
                A = A_M2 / A_M1;
                 
                for j = 1:V
                    J_var{j} = norm(A - T{j}, 'fro');
                end
                sum_gam = 0;
                for i = 1:V
                    alpha(i) = (-J_var{i} / kesai)^(1 / (kesai - 1));
                    sum_gam = sum_gam + alpha(i);
                end
                
                for k = 1:V
                    Y1{k} = Y1{k} + mu*(J{k} - T{k});
                end
                
                for k = 1:V
                    W{k} = W{k} + po*(P{k} - T{k} - E{k});
                end
                
                leq = P_tensor - T_tensor - E_tensor;
                leqm = max(abs(leq(:)));
                difT = max(abs(T_tensor(:) - Tpre(:)));
                difE = max(abs(E_tensor(:) - Epre(:)));
                err = max([leqm, difT, difE]);
             
                if err < tol
                    break;
                end
                
                iter = iter + 1;
                mu = min(mu * pho_mu, max_mu);
                po = min(po * pho_po, max_po);
            end
            
            time = toc;
            max_acc = 0;
         
            for i = 1:10
                [V, Eval, F, P, R, nmi, avgent, AR, ACC] = baseline_spectral_onRW_acc(A, numClust, gt, projev);

                if ACC > max_acc
                    max_acc = ACC;
                    current_result = {ACC, nmi, F, P, R, AR, avgent};
                end
            end
            
            ACC = cell2mat(current_result(1));
            if ACC > max_val
                max_val = cell2mat(current_result(1));
                best_record = [nOrder, lambda];
                best_result = current_result;
                best_time = time;
            end
        end
    end
end