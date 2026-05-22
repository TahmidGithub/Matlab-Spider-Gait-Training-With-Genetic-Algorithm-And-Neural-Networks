function train_spider_autoencoder()
% train autoencoder to learn spider joint-angle poses
 
    clc;
    fprintf('loading genetic algorithm dataset...\n');
    data = load('best_solutions_300x24.mat');

    if ~isfield(data, 'best_solutions')
        error("best_solutions variable missing in best_solutions_300x24.mat");
    end
    poses = data.best_solutions; 
    pose_dim = size(poses, 2);
    assert(pose_dim == 24, 'Expect poses N x 24');

    pose_min = min(poses, [], 1);   
    pose_max = max(poses, [], 1);  

    % avoid any spider joint having zero range
    zero_range = (pose_max - pose_min) < eps;
    pose_max(zero_range) = pose_max(zero_range) + 1e-6;

    poses_scaled = 2 * (poses - pose_min) ./ (pose_max - pose_min) - 1;

    % prepare input and target poses for autoencoder 
    X = poses_scaled;  
    Y = poses_scaled; 


    latent_dim = 10;

    layers = [
        featureInputLayer(24, "Name", "input")

        fullyConnectedLayer(64, "Name", "enc_fc1")
        reluLayer("Name", "enc_relu1")

        fullyConnectedLayer(32, "Name", "enc_fc2")
        reluLayer("Name", "enc_relu2")

        fullyConnectedLayer(latent_dim, "Name", "bottleneck")   

        fullyConnectedLayer(32, "Name", "dec_fc1")
        reluLayer("Name", "dec_relu1")

        fullyConnectedLayer(64, "Name", "dec_fc2")
        reluLayer("Name", "dec_relu2")

        fullyConnectedLayer(24, "Name", "out_fc")
        tanhLayer("Name", "tanh_out")  
        regressionLayer("Name","regression")
    ];

    options = trainingOptions("adam", ...
        "MaxEpochs", 800, ...
        "MiniBatchSize", 32, ...
        "InitialLearnRate", 1e-3, ...
        "Shuffle", "every-epoch", ...
        "Plots", "training-progress", ...
        "Verbose", true);

    fprintf('Training autoencoder (this may take a while)...\n');
    net = trainNetwork(X, Y, layers, options);


    layerNames = arrayfun(@(L) L.Name, net.Layers, 'UniformOutput', false);
    bottleneck_idx = find(strcmp(layerNames, 'bottleneck'), 1, 'first');
    if isempty(bottleneck_idx)
        error('Could not find bottleneck layer in trained network.');
    end

    decoder_layers = net.Layers(bottleneck_idx+1 : end-1); 
    % prepare decoder network that accepts latent_dim input
    decoder_input = featureInputLayer(latent_dim, "Name", "dec_input");
    decoder_net_layers = [decoder_input; decoder_layers; regressionLayer("Name","dec_regression")];
    decoderNet = layerGraph(decoder_net_layers);

    % Convert to a DAG network for prediction using assembleNetwork
    decoderNet = assembleNetwork(decoderNet);

    % save networks and scaling 
    save('spider_autoencoder.mat', 'net', 'decoderNet', 'pose_min', 'pose_max', 'latent_dim', '-v7.3');

    fprintf('Saved spider_autoencoder.mat with full net, decoderNet, scaling params.\n');
    fprintf('Training complete.\n');
end