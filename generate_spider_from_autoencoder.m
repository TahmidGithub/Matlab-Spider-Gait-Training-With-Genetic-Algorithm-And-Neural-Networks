function angles_batch = generate_spider_from_autoencoder(n)
    % generate n spider poses from autoencoder 

    if nargin < 1
        n = 300;
    end

    S = load('spider_autoencoder.mat', 'decoderNet', 'pose_min', 'pose_max', 'latent_dim');
    if ~isfield(S, 'decoderNet')
        error('decoderNet not found in spider_autoencoder.mat. Please run train_spider_autoencoder first.');
    end
    decoderNet = S.decoderNet;
    pose_min = S.pose_min;   
    pose_max = S.pose_max;   
    latent_dim = S.latent_dim;

    % preallocate joint angle outputs
    angles_batch = zeros(n, 24);

    fprintf('generating %d spider poses from decoder...\n', n);

    for k = 1:n
        % sample gait vetor for spider generation
        z = randn(1, latent_dim);
        % spider pose decoder generates joint angles

        pose_scaled = predict(decoderNet, z); 
        pose_unscaled = (pose_scaled + 1) / 2; 
        angles = pose_unscaled .* (pose_max - pose_min) + pose_min;
        for i = 1:24
            joint_type = mod(i-1,3)+1;
            if joint_type == 1       
                angles(i) = min(max(angles(i), -pi/6), pi/6);
            elseif joint_type == 2   
                angles(i) = min(max(angles(i), -pi/3), -pi/6);
            else                      
                angles(i) = min(max(angles(i), -pi/6), pi/6);
            end
        end

        angles_batch(k, :) = angles;
        fprintf('Pose %d/%d\n', k, n);
        plot_spider_pose(angles);
        drawnow;
        pause(0.08);
    end

    fprintf('Done. Generated %d poses.\n', n);
end